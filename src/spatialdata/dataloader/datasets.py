from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from anndata import AnnData
from geopandas import GeoDataFrame
from pandas import CategoricalDtype
from scipy.sparse import issparse
from torch.utils.data import Dataset
from xarray import DataArray, DataTree

from spatialdata._core.centroids import get_centroids
from spatialdata._core.operations.transform import transform
from spatialdata._core.operations.vectorize import to_circles
from spatialdata._core.query.relational_query import get_element_instances, join_spatialelement_table
from spatialdata._core.spatialdata import SpatialData
from spatialdata.models import (
    Image2DModel,
    Image3DModel,
    Labels2DModel,
    Labels3DModel,
    PointsModel,
    TableModel,
    get_axes_names,
    get_model,
    get_table_keys,
)
from spatialdata.transformations import BaseTransformation, get_transformation, set_transformation

__all__ = ["ImageTilesDataset"]


class ImageTilesDataset(Dataset):
    def __init__(self, sdata: SpatialData, regions_to_images: dict[str, str], 
                 regions_to_coordinate_systems: dict[str, str], tile_scale: float = 1.0,
                 tile_dim_in_units: float | None = None, rasterize: bool = False,
                 return_annotations: str | list[str] | None = None, table_name: str | None = None,
                 transform: Callable[[Any], Any] | None = None,
                 rasterize_kwargs: Mapping[str, Any] = MappingProxyType({})):
        self._sdata = sdata
        self._regions = list(regions_to_images.keys())
        self._coordinate_systems = list(regions_to_coordinate_systems.values())
        self._regions_to_images = regions_to_images
        self._regions_to_coordinate_systems = regions_to_coordinate_systems
        self._tile_scale = tile_scale
        self._tile_dim_in_units = tile_dim_in_units
        self._rasterize = rasterize
        self._return_annotations = return_annotations
        self._table_name = table_name
        self._transform = transform
        self._rasterize_kwargs = rasterize_kwargs
        
        self._validate(sdata, regions_to_images, regions_to_coordinate_systems, return_annotations, table_name)
        self._preprocess(tile_scale, tile_dim_in_units, rasterize, table_name)

    def _validate(self, sdata: SpatialData, regions_to_images: dict[str, str],
                 regions_to_coordinate_systems: dict[str, str],
                 return_annotations: str | list[str] | None, table_name: str | None) -> None:
        if not set(regions_to_images.keys()).issubset(set(regions_to_coordinate_systems.keys())):
            raise ValueError("regions_to_images and regions_to_coordinate_systems must have the same keys")
        
        for region in regions_to_images.keys():
            if region not in sdata.images and region not in sdata.labels and region not in sdata.shapes:
                raise ValueError(f"Region {region} not found in SpatialData")
            if regions_to_images[region] not in sdata.images:
                raise ValueError(f"Image {regions_to_images[region]} not found in SpatialData")
            
        if return_annotations is not None and table_name is None:
            if len(sdata.tables) == 0:
                raise ValueError("No tables found in SpatialData")
            if len(sdata.tables) > 1:
                raise ValueError("Multiple tables found in SpatialData but table_name not specified")
            self._table_name = list(sdata.tables.keys())[0]
        elif table_name is not None and table_name not in sdata.tables:
            raise ValueError(f"Table {table_name} not found in SpatialData")

    def _preprocess(self, tile_scale: float, tile_dim_in_units: float | None,
                   rasterize: bool, table_name: str | None) -> None:
        # Create dataset index
        index_data = []
        for region in self._regions:
            image = self._regions_to_images[region]
            cs = self._regions_to_coordinate_systems[region]
            
            # Get instances for the region
            element = self._sdata[region]
            if isinstance(element, (DataArray, DataTree)):
                element = self._ensure_single_scale(element)
            
            instances = get_element_instances(element)
            for instance in instances:
                index_data.append({
                    self.INSTANCE_KEY: instance,
                    self.CS_KEY: cs,
                    self.REGION_KEY: region,
                    self.IMAGE_KEY: image
                })
        
        self._dataset_index = pd.DataFrame(index_data)
        
        # Get tile coordinates
        circles = to_circles(self._sdata[self._regions[0]])
        self._tiles_coords = _get_tile_coords(
            circles,
            self._coordinate_systems[0],
            rasterize,
            tile_scale,
            tile_dim_in_units
        )
        
        # Filter table if needed
        if table_name is not None:
            table = self._sdata.tables[table_name]
            self._dataset_table = join_spatialelement_table(
                self._sdata,
                self._regions,
                table
            )
        else:
            self._dataset_table = None
            
        # Get dimensions
        if len(self._tiles_coords.columns) > 0:
            self._dims = [col for col in self._tiles_coords.columns if col not in ['extent', 'minx', 'miny', 'maxx', 'maxy']]
        else:
            self._dims = []

    @staticmethod
    def _ensure_single_scale(data: DataArray | DataTree) -> DataArray:
        if isinstance(data, DataTree):
            return data['scale0']
        return data

    @staticmethod
    def _return_function(idx: int, tile: Any, dataset_table: AnnData,
                        dataset_index: pd.DataFrame, table_name: str | None,
                        return_annot: str | list[str] | None) -> tuple[Any, Any] | SpatialData:
        if return_annot is None:
            return tile
        
        instance_id = dataset_index.iloc[idx][ImageTilesDataset.INSTANCE_KEY]
        if table_name is None:
            raise ValueError("Table name must be specified when return_annotations is not None")
            
        obs = dataset_table.obs.loc[instance_id]
        if isinstance(return_annot, str):
            if return_annot in obs:
                return tile, obs[return_annot]
            elif return_annot in dataset_table.var_names:
                return tile, dataset_table[instance_id, return_annot].X
            else:
                raise ValueError(f"Annotation {return_annot} not found in table")
        else:
            result = []
            for annot in return_annot:
                if annot in obs:
                    result.append(obs[annot])
                elif annot in dataset_table.var_names:
                    result.append(dataset_table[instance_id, annot].X)
                else:
                    raise ValueError(f"Annotation {annot} not found in table")
            return tile, result[0] if len(result) == 1 else result

    def _get_return(self, return_annot: str | list[str] | None,
                   table_name: str | None) -> Callable[[int, Any], tuple[Any, Any] | SpatialData]:
        return partial(
            self._return_function,
            dataset_table=self._dataset_table,
            dataset_index=self._dataset_index,
            table_name=table_name,
            return_annot=return_annot
        )

    def __len__(self) -> int:
        return len(self._dataset_index)

    def __getitem__(self, idx: int) -> Any | SpatialData:
        row = self._dataset_index.iloc[idx]
        region = row[self.REGION_KEY]
        image = row[self.IMAGE_KEY]
        cs = row[self.CS_KEY]
        instance_id = row[self.INSTANCE_KEY]
        
        # Get the tile (implementation depends on rasterize flag)
        tile = self._sdata[image]  # Simplified - actual implementation would need to extract specific tile
        
        if self._transform is not None:
            if self._return_annotations is not None:
                tile, annotations = self._get_return(self._return_annotations, self._table_name)(idx, tile)
                return self._transform((tile, annotations))
            else:
                return self._transform(tile)
        else:
            return self._get_return(self._return_annotations, self._table_name)(idx, tile)

    @property
    def regions(self) -> list[str]:
        return self._regions

    @regions.setter
    def regions(self, regions: list[str]) -> None:
        self._regions = regions

    @property
    def sdata(self) -> SpatialData:
        return self._sdata

    @sdata.setter
    def sdata(self, sdata: SpatialData) -> None:
        self._sdata = sdata

    @property
    def coordinate_systems(self) -> list[str]:
        return self._coordinate_systems

    @coordinate_systems.setter
    def coordinate_systems(self, coordinate_systems: list[str]) -> None:
        self._coordinate_systems = coordinate_systems

    @property
    def tiles_coords(self) -> pd.DataFrame:
        return self._tiles_coords

    @tiles_coords.setter
    def tiles_coords(self, tiles: pd.DataFrame) -> None:
        self._tiles_coords = tiles

    @property
    def dataset_index(self) -> pd.DataFrame:
        return self._dataset_index

    @dataset_index.setter
    def dataset_index(self, dataset_index: pd.DataFrame) -> None:
        self._dataset_index = dataset_index

    @property
    def dataset_table(self) -> AnnData:
        return self._dataset_table

    @dataset_table.setter
    def dataset_table(self, dataset_table: AnnData) -> None:
        self._dataset_table = dataset_table

    @property
    def dims(self) -> list[str]:
        return self._dims

    @dims.setter
    def dims(self, dims: list[str]) -> None:
        self._dims = dims


def _get_tile_coords(
    circles: GeoDataFrame,
    cs: str,
    rasterize: bool,
    tile_scale: float | None = None,
    tile_dim_in_units: float | None = None,
) -> pd.DataFrame:
    """Get the (transformed) centroid of the region and the extent."""
    transform(circles, to_coordinate_system=cs)
    if tile_dim_in_units is not None:
        circles.radius = tile_dim_in_units / 2
    else:
        circles.radius *= tile_scale
    # if rasterize is True, the tile dim is determined from the diameter of the circles in cs; else we need to
    # transform the circles to the intrinsic coordinate system of the element
    if not rasterize:
        transformation = get_transformation(circles, to_coordinate_system=cs)
        assert isinstance(transformation, BaseTransformation)
        back_transformation = transformation.inverse()
        set_transformation(circles, back_transformation, to_coordinate_system="intrinsic_of_element")
        transform(circles, to_coordinate_system="intrinsic_of_element")

    # extent, aka the tile size
    extent = (circles.radius * 2).values.reshape(-1, 1)
    centroids_points = get_centroids(circles, coordinate_system=cs)
    axes = get_axes_names(centroids_points)
    centroids_numpy = centroids_points.compute().values

    # get min and max coordinates
    min_coordinates = np.array(centroids_numpy) - extent / 2
    max_coordinates = np.array(centroids_numpy) + extent / 2

    # return a dataframe with columns e.g.  ["x", "y", "extent", "minx", "miny", "maxx", "maxy"]
    return pd.DataFrame(
        np.hstack([centroids_numpy, extent, min_coordinates, max_coordinates]),
        columns=list(axes) + ["extent"] + ["min" + ax for ax in axes] + ["max" + ax for ax in axes],
    )
