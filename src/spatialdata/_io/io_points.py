import os
from collections.abc import MutableMapping
from pathlib import Path

import zarr
from dask.dataframe import DataFrame as DaskDataFrame
from dask.dataframe import read_parquet
from ome_zarr.format import Format

from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    _write_metadata,
    overwrite_coordinate_transformations_non_raster,
)
from spatialdata._io.format import CurrentPointsFormat, PointsFormats, _parse_version
from spatialdata.models import get_axes_names
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)


def _read_points(
    store: str | Path | MutableMapping | zarr.Group,  # type: ignore[type-arg]
) -> DaskDataFrame:
    """Read points from a zarr store."""
    assert isinstance(store, str | Path)
    f = zarr.open(store, mode="r")

    version = _parse_version(f, expect_attrs_key=True)
    assert version is not None
    format = PointsFormats[version]

    path = os.path.join(f._store.path, f.path, "points.parquet")
    # cache on remote file needed for parquet reader to work
    # TODO: allow reading in the metadata without caching all the data
    points = read_parquet("simplecache::" + path if path.startswith("http") else path)
    assert isinstance(points, DaskDataFrame)

    transformations = _get_transformations_from_ngff_dict(f.attrs.asdict()["coordinateTransformations"])
    _set_transformations(points, transformations)

    attrs = format.attrs_from_dict(f.attrs.asdict())
    if len(attrs):
        points.attrs["spatialdata_attrs"] = attrs
    return points


def write_points(points: DaskDataFrame, group: zarr.Group, name: str,
    group_type: str='ngff:points', format: Format=CurrentPointsFormat()
    ) ->None:
    """Write points data to a zarr group.
    
    Args:
        points: The points data to write
        group: The zarr group to write to
        name: The name of the points dataset
        group_type: The type of the group (default: 'ngff:points')
        format: The format to use for writing (default: CurrentPointsFormat())
    """
    # Create a subgroup for the points
    points_group = group.create_group(name)
    
    # Write the points data to parquet
    points_path = os.path.join(points_group._store.path, points_group.path, "points.parquet")
    points.to_parquet(points_path)
    
    # Get and write transformations
    transformations = _get_transformations(points)
    overwrite_coordinate_transformations_non_raster(points_group, transformations)
    
    # Write metadata
    metadata = {}
    if "spatialdata_attrs" in points.attrs:
        metadata.update(format.attrs_to_dict(points.attrs["spatialdata_attrs"]))
    _write_metadata(points_group, metadata, group_type=group_type, format=format)
