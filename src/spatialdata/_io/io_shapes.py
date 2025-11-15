from collections.abc import MutableMapping
from pathlib import Path

import numpy as np
import zarr
from geopandas import GeoDataFrame, read_parquet
from ome_zarr.format import Format
from shapely import from_ragged_array, to_ragged_array

from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    _write_metadata,
    overwrite_coordinate_transformations_non_raster,
)
from spatialdata._io.format import (
    CurrentShapesFormat,
    ShapesFormats,
    ShapesFormatV01,
    ShapesFormatV02,
    _parse_version,
)
from spatialdata.models import ShapesModel, get_axes_names
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)


def _read_shapes(
    store: str | Path | MutableMapping | zarr.Group,  # type: ignore[type-arg]
) -> GeoDataFrame:
    """Read shapes from a zarr store."""
    assert isinstance(store, str | Path)
    f = zarr.open(store, mode="r")
    version = _parse_version(f, expect_attrs_key=True)
    assert version is not None
    format = ShapesFormats[version]

    if isinstance(format, ShapesFormatV01):
        coords = np.array(f["coords"])
        index = np.array(f["Index"])
        typ = format.attrs_from_dict(f.attrs.asdict())
        if typ.name == "POINT":
            radius = np.array(f["radius"])
            geometry = from_ragged_array(typ, coords)
            geo_df = GeoDataFrame({"geometry": geometry, "radius": radius}, index=index)
        else:
            offsets_keys = [k for k in f if k.startswith("offset")]
            offsets = tuple(np.array(f[k]).flatten() for k in offsets_keys)
            geometry = from_ragged_array(typ, coords, offsets)
            geo_df = GeoDataFrame({"geometry": geometry}, index=index)
    elif isinstance(format, ShapesFormatV02):
        path = Path(f._store.path) / f.path / "shapes.parquet"
        geo_df = read_parquet(path)
    else:
        raise ValueError(
            f"Unsupported shapes format {format} from version {version}. Please update the spatialdata library."
        )

    transformations = _get_transformations_from_ngff_dict(f.attrs.asdict()["coordinateTransformations"])
    _set_transformations(geo_df, transformations)
    return geo_df


def write_shapes(shapes: GeoDataFrame, group: zarr.Group, name: str,
    group_type: str='ngff:shapes', format: Format=CurrentShapesFormat()
    ) ->None:
    """Write shapes to a zarr group."""
    ShapesModel.validate(shapes)
    shapes_group = group.create_group(name)
    shapes_group.attrs["type"] = group_type
    
    if isinstance(format, ShapesFormatV01):
        geometry = shapes.geometry
        typ = geometry.iloc[0].geom_type
        coords, *offsets = to_ragged_array(geometry)
        shapes_group.array("coords", coords)
        
        if typ == "Point":
            shapes_group.array("radius", shapes["radius"].values)
        
        for i, offset in enumerate(offsets):
            shapes_group.array(f"offset{i}", offset)
        
        shapes_group.attrs["geometry_type"] = typ
        shapes_group.attrs["version"] = format.version
        
    elif isinstance(format, ShapesFormatV02):
        path = Path(shapes_group.store.path) / shapes_group.path / "shapes.parquet"
        shapes.to_parquet(path)
        shapes_group.attrs["version"] = format.version
    
    else:
        raise ValueError(f"Unsupported shapes format {format}")
    
    transformations = _get_transformations(shapes)
    _write_metadata(
        shapes_group,
        axes=get_axes_names(shapes),
        coordinate_transformations=transformations,
    )
    overwrite_coordinate_transformations_non_raster(shapes_group, transformations)
