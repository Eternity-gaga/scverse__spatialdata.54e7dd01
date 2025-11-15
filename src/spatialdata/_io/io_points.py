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


def _read_points(store: (str | Path | MutableMapping | zarr.Group)
    ) ->DaskDataFrame:
    """Read points from a zarr store."""
    if isinstance(store, (str, Path)):
        group = zarr.open(store, mode="r")
    elif isinstance(store, MutableMapping):
        group = zarr.open(store, mode="r")
    else:
        group = store
    
    parquet_path = Path(group._store.path) / group.path / "points.parquet"
    ddf = read_parquet(str(parquet_path))
    
    # Restore any transformations from the group's attributes
    transformations = _get_transformations_from_ngff_dict(group.attrs)
    if transformations is not None:
        _set_transformations(ddf, transformations)
    
    return ddf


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

    # The following code iterates through all columns in the 'points' DataFrame. If the column's datatype is
    # 'category', it checks whether the categories of this column are known. If not, it explicitly converts the
    # categories to known categories using 'c.cat.as_known()' and assigns the transformed Series back to the original
    # DataFrame. This step is crucial when the number of categories exceeds 127, as pyarrow defaults to int8 for
    # unknown categories which can only hold values from -128 to 127.
    for column_name in points.columns:
        c = points[column_name]
        if c.dtype == "category" and not c.cat.known:
            c = c.cat.as_known()
            points[column_name] = c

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
