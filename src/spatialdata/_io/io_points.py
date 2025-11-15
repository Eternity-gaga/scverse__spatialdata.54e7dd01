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


def write_points(
    points: DaskDataFrame,
    group: zarr.Group,
    name: str,
    group_type: str = "ngff:points",
    format: Format = CurrentPointsFormat(),
) -> None:
    axes = get_axes_names(points)
    t = _get_transformations(points)

    points_groups = group.require_group(name)
    path = Path(points_groups._store.path) / points_groups.path / "points.parquet"

    points.to_parquet(path)

    attrs = format.attrs_to_dict(points.attrs)
    attrs["version"] = format.spatialdata_format_version

    _write_metadata(
        points_groups,
        group_type=group_type,
        axes=list(axes),
        attrs=attrs,
    )
    assert t is not None
    overwrite_coordinate_transformations_non_raster(group=points_groups, axes=axes, transformations=t)
