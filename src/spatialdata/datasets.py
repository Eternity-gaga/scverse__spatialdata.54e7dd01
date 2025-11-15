"""SpatialData datasets."""

from __future__ import annotations

from typing import Any, Literal

import dask.dataframe.core
import numpy as np
import pandas as pd
import scipy
from anndata import AnnData
from dask.dataframe import DataFrame as DaskDataFrame
from geopandas import GeoDataFrame
from numpy.random import default_rng
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Point, Polygon
from skimage.segmentation import slic
from xarray import DataArray, DataTree

from spatialdata._core.operations.aggregate import aggregate
from spatialdata._core.query.relational_query import get_element_instances
from spatialdata._core.spatialdata import SpatialData
from spatialdata._logging import logger
from spatialdata._types import ArrayLike
from spatialdata.models import (
    Image2DModel,
    Labels2DModel,
    PointsModel,
    ShapesModel,
    TableModel,
)
from spatialdata.transformations import Identity

__all__ = ["blobs", "raccoon"]


def blobs(
    length: int = 512,
    n_points: int = 200,
    n_shapes: int = 5,
    extra_coord_system: str | None = None,
    n_channels: int = 3,
    c_coords: str | list[str] | None = None,
) -> SpatialData:
    """
    Blobs dataset.

    Parameters
    ----------
    length
        Length of the image/labels.
    n_points
        Number of points to generate.
    n_shapes
        Number of max shapes to generate.
        At most, as if overlapping they will be discarded
    extra_coord_system
        Extra coordinate space on top of the standard global coordinate space. Will have only identity transform.
    n_channels
        Number of channels of the image


    Returns
    -------
    SpatialData object with blobs dataset.
    """
    return BlobsDataset(
        length=length,
        n_points=n_points,
        n_shapes=n_shapes,
        extra_coord_system=extra_coord_system,
        n_channels=n_channels,
        c_coords=c_coords,
    ).blobs()


def raccoon() -> SpatialData:
    """Raccoon dataset."""
    return RaccoonDataset().raccoon()


class RaccoonDataset:
    """Raccoon dataset."""

    def __init__(self) -> None:
        """Initialize the raccoon dataset."""
        self.length = 512
        self.n_points = 100
        self.n_shapes = 3
        self.transformations = {"global": Identity()}
        self.n_channels = 3

    def raccoon(self) -> SpatialData:
        """Generate the raccoon dataset."""
        # Create a simple raccoon face pattern
        image = self._create_raccoon_image(self.transformations, self.length, self.n_channels)
        
        # Create labels (segmentation of the raccoon face)
        labels = self._create_raccoon_labels(self.transformations, self.length)
        
        # Create points that could represent whiskers
        points = self._create_raccoon_points(self.transformations, self.length, self.n_points)
        
        # Create shapes that could represent eyes and nose
        shapes = self._create_raccoon_shapes(self.transformations, self.length, self.n_shapes)
        
        # Create a simple table annotation
        adata = aggregate(values=image, by=labels).tables["table"]
        adata.obs["region"] = pd.Categorical(["raccoon_labels"] * len(adata))
        adata.obs["instance_id"] = adata.obs_names.astype(int)
        del adata.uns[TableModel.ATTRS_KEY]
        table = TableModel.parse(adata, region="raccoon_labels", region_key="region", instance_key="instance_id")

        return SpatialData(
            images={"raccoon_image": image},
            labels={"raccoon_labels": labels},
            points={"raccoon_points": points},
            shapes={"raccoon_shapes": shapes},
            tables=table,
        )

    def _create_raccoon_image(
        self, transformations: dict[str, Any], length: int, n_channels: int
    ) -> DataArray:
        """Create a simple raccoon face pattern."""
        # Create a basic raccoon face pattern with dark mask and light face
        y, x = np.ogrid[:length, :length]
        mask = ((x - length/2)**2 + (y - length/2)**2) < (length/3)**2  # face circle
        eye_mask = ((x - length/3)**2 + (y - length/3)**2) < (length/10)**2  # left eye
        eye_mask |= ((x - 2*length/3)**2 + (y - length/3)**2) < (length/10)**2  # right eye
        
        # Create RGB channels
        r = np.zeros((length, length))
        g = np.zeros((length, length))
        b = np.zeros((length, length))
        
        # Face (light gray)
        r[mask] = 0.8
        g[mask] = 0.8
        b[mask] = 0.8
        
        # Eyes (black)
        r[eye_mask] = 0
        g[eye_mask] = 0
        b[eye_mask] = 0
        
        # Nose area (dark triangle)
        nose_mask = (y > length/2) & (abs(x - length/2) < (length/6 - (y - length/2)/2))
        r[nose_mask] = 0.2
        g[nose_mask] = 0.2
        b[nose_mask] = 0.2
        
        image = np.stack([r, g, b], axis=0)
        return Image2DModel.parse(image, transformations=transformations, dims=["c", "y", "x"])

    def _create_raccoon_labels(self, transformations: dict[str, Any], length: int) -> DataArray:
        """Create segmentation labels for raccoon features."""
        y, x = np.ogrid[:length, :length]
        labels = np.zeros((length, length), dtype=np.int16)
        
        # Face (label 1)
        face_mask = ((x - length/2)**2 + (y - length/2)**2) < (length/3)**2
        labels[face_mask] = 1
        
        # Eyes (labels 2 and 3)
        left_eye = ((x - length/3)**2 + (y - length/3)**2) < (length/10)**2
        right_eye = ((x - 2*length/3)**2 + (y - length/3)**2) < (length/10)**2
        labels[left_eye] = 2
        labels[right_eye] = 3
        
        # Nose (label 4)
        nose_mask = (y > length/2) & (abs(x - length/2) < (length/6 - (y - length/2)/2))
        labels[nose_mask] = 4
        
        return Labels2DModel.parse(labels, transformations=transformations, dims=["y", "x"])

    def _create_raccoon_points(
        self, transformations: dict[str, Any], length: int, n_points: int
    ) -> DaskDataFrame:
        """Create points representing raccoon whiskers."""
        rng = default_rng(42)
        
        # Create whisker points around the nose area
        nose_y = length * 0.6
        nose_x = length / 2
        whisker_length = length / 3
        
        # Generate points along whisker lines
        points = []
        for angle in np.linspace(-np.pi/4, np.pi/4, n_points//2):
            x = nose_x + np.cos(angle) * whisker_length * rng.random()
            y = nose_y + np.sin(angle) * whisker_length * rng.random()
            points.append([x, y])
        
        # Add some random points around the face
        for _ in range(n_points - len(points)):
            angle = rng.uniform(0, 2*np.pi)
            radius = rng.uniform(length/4, length/3)
            x = nose_x + np.cos(angle) * radius
            y = nose_y + np.sin(angle) * radius - length/6
            points.append([x, y])
            
        arr = np.array(points, dtype=np.float64)
        annotation = pd.DataFrame({
            "genes": ["whisker"] * len(arr),
            "instance_id": np.arange(len(arr)),
        })
        return PointsModel.parse(
            arr, transformations=transformations, 
            annotation=annotation, feature_key="genes", instance_key="instance_id"
        )

    def _create_raccoon_shapes(
        self, transformations: dict[str, Any], length: int, n_shapes: int
    ) -> GeoDataFrame:
        """Create shapes representing raccoon features."""
        # Create eyes and nose as shapes
        shapes = []
        
        # Left eye
        eye1 = Point(length/3, length/3).buffer(length/10)
        shapes.append(eye1)
        
        # Right eye
        eye2 = Point(2*length/3, length/3).buffer(length/10)
        shapes.append(eye2)
        
        # Nose (triangle)
        nose_y = length * 0.6
        nose_x = length / 2
        nose_width = length / 6
        nose = Polygon([
            (nose_x, nose_y),
            (nose_x - nose_width/2, nose_y + nose_width),
            (nose_x + nose_width/2, nose_y + nose_width)
        ])
        shapes.append(nose)
        
        # Add additional shapes if needed
        for i in range(n_shapes - 3):
            y = length * 0.7 + i * length/10
            x = length/2 + (i % 2) * length/10 - length/20
            shapes.append(Point(x, y).buffer(length/20))
            
        return ShapesModel.parse(
            GeoDataFrame({"geometry": shapes}), 
            transformations=transformations
        )


class BlobsDataset:
    """Blobs dataset."""

    def __init__(
        self,
        length: int = 512,
        n_points: int = 200,
        n_shapes: int = 5,
        extra_coord_system: str | None = None,
        n_channels: int = 3,
        c_coords: str | list[str] | None = None,
    ) -> None:
        """
        Blobs dataset.

        Parameters
        ----------
        length
            Length of the image/labels.
        n_points
            Number of points to generate.
        n_shapes
            Number of max shapes to generate.
            At most, as if overlapping they will be discarded
        extra_coord_system
            Extra coordinate space on top of the standard global coordinate space. Will have only identity transform.
        n_channels
            Number of channels of the image
        """
        self.length = length
        self.n_points = n_points
        self.n_shapes = n_shapes
        self.transformations = {"global": Identity()}
        self.c_coords = c_coords
        if c_coords is not None:
            if n_channels != len(c_coords):
                logger.info(
                    f"Number of channels ({n_channels}) and c_coords ({len(c_coords)}) do not match; ignoring "
                    f"n_channels value"
                )
            n_channels = len(c_coords)
        self.n_channels = n_channels
        if extra_coord_system:
            self.transformations[extra_coord_system] = Identity()

    def blobs(
        self,
    ) -> SpatialData:
        """Blobs dataset."""
        image = self._image_blobs(self.transformations, self.length, self.n_channels, self.c_coords)
        multiscale_image = self._image_blobs(
            self.transformations, self.length, self.n_channels, self.c_coords, multiscale=True
        )
        labels = self._labels_blobs(self.transformations, self.length)
        multiscale_labels = self._labels_blobs(self.transformations, self.length, multiscale=True)
        points = self._points_blobs(self.transformations, self.length, self.n_points)
        circles = self._circles_blobs(self.transformations, self.length, self.n_shapes)
        polygons = self._polygons_blobs(self.transformations, self.length, self.n_shapes)
        multipolygons = self._polygons_blobs(self.transformations, self.length, self.n_shapes, multipolygons=True)
        adata = aggregate(values=image, by=labels).tables["table"]
        adata.obs["region"] = pd.Categorical(["blobs_labels"] * len(adata))
        adata.obs["instance_id"] = adata.obs_names.astype(int)
        del adata.uns[TableModel.ATTRS_KEY]
        table = TableModel.parse(adata, region="blobs_labels", region_key="region", instance_key="instance_id")

        return SpatialData(
            images={"blobs_image": image, "blobs_multiscale_image": multiscale_image},
            labels={"blobs_labels": labels, "blobs_multiscale_labels": multiscale_labels},
            points={"blobs_points": points},
            shapes={"blobs_circles": circles, "blobs_polygons": polygons, "blobs_multipolygons": multipolygons},
            tables=table,
        )

    def _image_blobs(
        self,
        transformations: dict[str, Any] | None = None,
        length: int = 512,
        n_channels: int = 3,
        c_coords: str | list[str] | None = None,
        multiscale: bool = False,
    ) -> DataArray | DataTree:
        masks = []
        for i in range(n_channels):
            mask = self._generate_blobs(length=length, seed=i)
            mask = (mask - mask.min()) / np.ptp(mask)
            masks.append(mask)

        x = np.stack(masks, axis=0)
        dims = ["c", "y", "x"]
        if not multiscale:
            return Image2DModel.parse(x, transformations=transformations, dims=dims, c_coords=c_coords)
        return Image2DModel.parse(
            x, transformations=transformations, dims=dims, c_coords=c_coords, scale_factors=[2, 2]
        )

    def _labels_blobs(
        self, transformations: dict[str, Any] | None = None, length: int = 512, multiscale: bool = False
    ) -> DataArray | DataTree:
        """Create a 2D labels."""
        from scipy.ndimage import watershed_ift

        # from skimage
        mask = self._generate_blobs(length=length)
        threshold = np.percentile(mask, 100 * (1 - 0.3))
        inputs = np.logical_not(mask < threshold).astype(np.uint8)
        # use watershed from scipy
        xm, ym = np.ogrid[0:length:10, 0:length:10]
        markers = np.zeros_like(inputs).astype(np.int16)
        markers[xm, ym] = np.arange(xm.size * ym.size).reshape((xm.size, ym.size))
        out = watershed_ift(inputs, markers)
        out[xm, ym] = out[xm - 1, ym - 1]  # remove the isolate seeds
        # reindex by frequency
        val, counts = np.unique(out, return_counts=True)
        sorted_idx = np.argsort(counts)
        for i, idx in enumerate(sorted_idx[::-1]):
            if (not i % 7) or (i == 0):
                out[out == val[idx]] = 0
            else:
                out[out == val[idx]] = i
        dims = ["y", "x"]
        if not multiscale:
            return Labels2DModel.parse(out, transformations=transformations, dims=dims)
        return Labels2DModel.parse(out, transformations=transformations, dims=dims, scale_factors=[2, 2])

    def _generate_blobs(self, length: int = 512, seed: int | None = None) -> ArrayLike:
        from scipy.ndimage import gaussian_filter

        rng = default_rng(42) if seed is None else default_rng(seed)
        # from skimage
        shape = tuple([length] * 2)
        mask = np.zeros(shape)
        n_pts = max(int(1.0 / 0.1) ** 2, 1)
        points = (length * rng.random((2, n_pts))).astype(int)
        mask[tuple(indices for indices in points)] = 1
        mask = gaussian_filter(mask, sigma=0.25 * length * 0.1)
        assert isinstance(mask, np.ndarray)
        return mask

    def _points_blobs(
        self, transformations: dict[str, Any] | None = None, length: int = 512, n_points: int = 200
    ) -> DaskDataFrame:
        rng = default_rng(42)
        padding = 1
        arr = rng.integers(padding, length - padding, size=(n_points, 2)).astype(np.int64)
        # randomly assign some values from v to the points
        points_assignment0 = rng.integers(0, 10, size=arr.shape[0]).astype(np.int64)
        genes = rng.choice(["gene_a", "gene_b"], size=arr.shape[0])
        annotation = pd.DataFrame(
            {
                "genes": genes,
                "instance_id": points_assignment0,
            },
        )
        return PointsModel.parse(
            arr, transformations=transformations, annotation=annotation, feature_key="genes", instance_key="instance_id"
        )

    def _circles_blobs(
        self, transformations: dict[str, Any] | None = None, length: int = 512, n_shapes: int = 5
    ) -> GeoDataFrame:
        midpoint = length // 2
        halfmidpoint = midpoint // 2
        radius = length // 10
        circles = GeoDataFrame(
            {
                "geometry": self._generate_random_points(n_shapes, (midpoint - halfmidpoint, midpoint + halfmidpoint)),
                "radius": radius,
            }
        )
        return ShapesModel.parse(circles, transformations=transformations)

    def _polygons_blobs(
        self,
        transformations: dict[str, Any] | None = None,
        length: int = 512,
        n_shapes: int = 5,
        multipolygons: bool = False,
    ) -> GeoDataFrame:
        midpoint = length // 2
        halfmidpoint = midpoint // 2
        poly = GeoDataFrame(
            {
                "geometry": self._generate_random_polygons(
                    n_shapes, (midpoint - halfmidpoint, midpoint + halfmidpoint), multipolygons=multipolygons
                )
            }
        )
        return ShapesModel.parse(poly, transformations=transformations)

    # function that generates random shapely polygons given a bounding box
    def _generate_random_polygons(
        self, n: int, bbox: tuple[int, int], multipolygons: bool = False
    ) -> list[Polygon | MultiPolygon]:
        def get_poly(i: int) -> Polygon:
            return Polygon(
                [
                    (x + default_rng(i + 1).uniform(0, maxx // 4), y + default_rng(i).uniform(0, maxy // 4)),
                    (x + default_rng(i + 2).uniform(0, maxx // 4), y),
                    (x, y + default_rng(i + 3).uniform(0, maxy // 4)),
                ]
            )

        minx = miny = bbox[0]
        maxx = maxy = bbox[1]
        polygons: list[Polygon] = []
        for i in range(n):
            # generate random points
            rng1 = default_rng(i)
            x = rng1.uniform(minx, maxx)
            y = rng1.uniform(miny, maxy)
            # generate random polygon
            poly = get_poly(i)
            # check if the polygon overlaps with any of the existing polygons
            if not any(poly.overlaps(p) for p in polygons):
                polygons.append(poly)
                if multipolygons:
                    # Add a second polygon to replace the previous one to have a multipolygon instead of a single
                    # polygon. In doing so we make sure that the second polygon is not overlapping with the first one,
                    # by translating it by the size of the first polygon.
                    poly2 = get_poly(i)
                    last = polygons.pop()

                    # Calculate the size of the polygon
                    (minx, miny, maxx, maxy) = poly2.bounds
                    dx = maxx - minx
                    dy = maxy - miny

                    # Translate the polygon
                    poly2 = translate(poly2, xoff=dx, yoff=dy)

                    polygons.append(MultiPolygon([last, poly2]))
        return polygons

    # function that generates random shapely points given a bounding box
    def _generate_random_points(self, n: int, bbox: tuple[int, int]) -> list[Point]:
        minx = miny = bbox[0]
        maxx = maxy = bbox[1]
        points: list[Point] = []
        for i in range(n):
            # generate random points
            rng1 = default_rng(i)
            x = rng1.uniform(minx, maxx)
            y = rng1.uniform(miny, maxy)
            # generate random polygon
            point = Point(x, y)
            points.append(point)
        return points


BlobsTypes = Literal[
    "blobs_labels", "blobs_multiscale_labels", "blobs_circles", "blobs_polygons", "blobs_multipolygons"
]


def blobs_annotating_element(name: BlobsTypes) -> SpatialData:
    """
    Return the blobs dataset with the desired element annotated by the table.

    Parameters
    ----------
    name
        Name of the element to annotate. One of "blobs_labels", "blobs_multiscale_labels", "blobs_circles",
        "blobs_polygons", "blobs_multipolygons".

    Returns
    -------
    SpatialData object with the desired element annotated by the table.
    """
    sdata = blobs(length=50)
    if name in ["blobs_labels", "blobs_multiscale_labels"]:
        instance_id = get_element_instances(sdata[name]).tolist()
    else:
        index = sdata[name].index
        instance_id = index.compute().tolist() if isinstance(index, dask.dataframe.core.Index) else index.tolist()
    n = len(instance_id)
    new_table = AnnData(shape=(n, 0), obs={"region": [name for _ in range(n)], "instance_id": instance_id})
    new_table = TableModel.parse(new_table, region=name, region_key="region", instance_key="instance_id")
    del sdata.tables["table"]
    sdata["table"] = new_table
    return sdata
