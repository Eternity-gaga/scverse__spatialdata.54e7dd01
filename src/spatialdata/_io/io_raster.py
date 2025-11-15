from pathlib import Path
from typing import Any, Literal

import dask.array as da
import numpy as np
import zarr
from ome_zarr.format import Format
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Label, Multiscales, Node, Reader
from ome_zarr.types import JSONDict
from ome_zarr.writer import _get_valid_axes
from ome_zarr.writer import write_image as write_image_ngff
from ome_zarr.writer import write_labels as write_labels_ngff
from ome_zarr.writer import write_multiscale as write_multiscale_ngff
from ome_zarr.writer import write_multiscale_labels as write_multiscale_labels_ngff
from xarray import DataArray, Dataset, DataTree

from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    overwrite_coordinate_transformations_raster,
)
from spatialdata._io.format import (
    CurrentRasterFormat,
    RasterFormats,
    RasterFormatV01,
    _parse_version,
)
from spatialdata._utils import get_pyramid_levels
from spatialdata.models._utils import get_channel_names
from spatialdata.models.models import ATTRS_KEY
from spatialdata.transformations._utils import (
    _get_transformations,
    _get_transformations_xarray,
    _set_transformations,
    compute_coordinates,
)


def _read_multiscale(store: (str | Path), raster_type: Literal['image',
    'labels']) ->(DataArray | DataTree):
    """Read multiscale raster data (image or labels) from Zarr store.
    
    Args:
        store: Path to Zarr store
        raster_type: Either 'image' or 'labels'
    
    Returns:
        DataArray or DataTree containing the raster data
    """
    location = ZarrLocation(store)
    reader = Reader(location)
    nodes = list(reader())
    
    if not nodes:
        raise ValueError(f"No {raster_type} data found in {store}")
    
    # Find the node matching our raster_type
    target_node = None
    for node in nodes:
        if raster_type == "image" and Multiscales.matches(node):
            target_node = node
            break
        elif raster_type == "labels" and Label.matches(node):
            target_node = node
            break
    
    if target_node is None:
        raise ValueError(f"No {raster_type} data found in {store}")
    
    # Get the data and metadata
    data = target_node.data
    metadata = target_node.metadata
    
    # Handle single-scale vs multi-scale
    if isinstance(data, (list, tuple)):
        # Multi-scale case - create DataTree
        tree = DataTree(name=raster_type)
        for i, (arr, meta) in enumerate(zip(data, metadata)):
            if isinstance(arr, da.Array):
                arr = arr.compute()
            
            # Create DataArray for this scale level
            dims = meta["axes"]
            coords = compute_coordinates(arr.shape, dims)
            xdata = DataArray(
                data=arr,
                dims=dims,
                coords=coords,
                attrs={ATTRS_KEY: {"version": _parse_version(meta.get("version", "0.1"))}},
            )
            
            # Get transformations from metadata
            transformations = _get_transformations_from_ngff_dict(meta)
            if transformations:
                _set_transformations(xdata, transformations)
            
            # Add to DataTree
            tree[f"scale{i}"] = xdata
        return tree
    else:
        # Single-scale case - return DataArray
        if isinstance(data, da.Array):
            data = data.compute()
        
        meta = metadata[0] if isinstance(metadata, (list, tuple)) else metadata
        dims = meta["axes"]
        coords = compute_coordinates(data.shape, dims)
        xdata = DataArray(
            data=data,
            dims=dims,
            coords=coords,
            attrs={ATTRS_KEY: {"version": _parse_version(meta.get("version", "0.1"))}},
        )
        
        # Get transformations from metadata
        transformations = _get_transformations_from_ngff_dict(meta)
        if transformations:
            _set_transformations(xdata, transformations)
        
        return xdata


def _write_raster(
    raster_type: Literal["image", "labels"],
    raster_data: DataArray | DataTree,
    group: zarr.Group,
    name: str,
    format: Format = CurrentRasterFormat(),
    storage_options: JSONDict | list[JSONDict] | None = None,
    label_metadata: JSONDict | None = None,
    **metadata: str | JSONDict | list[JSONDict],
) -> None:
    assert raster_type in ["image", "labels"]
    # the argument "name" and "label_metadata" are only used for labels (to be precise, name is used in
    # write_multiscale_ngff() when writing metadata, but name is not used in write_image_ngff(). Maybe this is bug of
    # ome-zarr-py. In any case, we don't need that metadata and we use the argument name so that when we write labels
    # the correct group is created by the ome-zarr-py APIs. For images we do it manually in the function
    # _get_group_for_writing_data()
    if raster_type == "image":
        assert label_metadata is None
    else:
        metadata["name"] = name
        metadata["label_metadata"] = label_metadata

    write_single_scale_ngff = write_image_ngff if raster_type == "image" else write_labels_ngff
    write_multi_scale_ngff = write_multiscale_ngff if raster_type == "image" else write_multiscale_labels_ngff

    group_data = group.require_group(name) if raster_type == "image" else group

    def _get_group_for_writing_transformations() -> zarr.Group:
        if raster_type == "image":
            return group.require_group(name)
        return group["labels"][name]

    # convert channel names to channel metadata in omero
    if raster_type == "image":
        metadata["metadata"] = {"omero": {"channels": []}}
        channels = get_channel_names(raster_data)
        for c in channels:
            metadata["metadata"]["omero"]["channels"].append({"label": c})  # type: ignore[union-attr, index, call-overload]

    if isinstance(raster_data, DataArray):
        data = raster_data.data
        transformations = _get_transformations(raster_data)
        input_axes: tuple[str, ...] = tuple(raster_data.dims)
        chunks = raster_data.chunks
        parsed_axes = _get_valid_axes(axes=list(input_axes), fmt=format)
        if storage_options is not None:
            if "chunks" not in storage_options and isinstance(storage_options, dict):
                storage_options["chunks"] = chunks
        else:
            storage_options = {"chunks": chunks}
        # Scaler needs to be None since we are passing the data already downscaled for the multiscale case.
        # We need this because the argument of write_image_ngff is called image while the argument of
        # write_labels_ngff is called label.
        metadata[raster_type] = data
        write_single_scale_ngff(
            group=group_data,
            scaler=None,
            fmt=format,
            axes=parsed_axes,
            coordinate_transformations=None,
            storage_options=storage_options,
            **metadata,
        )
        assert transformations is not None
        overwrite_coordinate_transformations_raster(
            group=_get_group_for_writing_transformations(), transformations=transformations, axes=input_axes
        )
    elif isinstance(raster_data, DataTree):
        data = get_pyramid_levels(raster_data, attr="data")
        list_of_input_axes: list[Any] = get_pyramid_levels(raster_data, attr="dims")
        assert len(set(list_of_input_axes)) == 1
        input_axes = list_of_input_axes[0]
        # saving only the transformations of the first scale
        d = dict(raster_data["scale0"])
        assert len(d) == 1
        xdata = d.values().__iter__().__next__()
        transformations = _get_transformations_xarray(xdata)
        assert transformations is not None
        assert len(transformations) > 0
        chunks = get_pyramid_levels(raster_data, "chunks")
        # coords = iterate_pyramid_levels(raster_data, "coords")
        parsed_axes = _get_valid_axes(axes=list(input_axes), fmt=format)
        storage_options = [{"chunks": chunk} for chunk in chunks]
        dask_delayed = write_multi_scale_ngff(
            pyramid=data,
            group=group_data,
            fmt=format,
            axes=parsed_axes,
            coordinate_transformations=None,
            storage_options=storage_options,
            **metadata,
            compute=False,
        )
        # Compute all pyramid levels at once to allow Dask to optimize the computational graph.
        da.compute(*dask_delayed)
        assert transformations is not None
        overwrite_coordinate_transformations_raster(
            group=_get_group_for_writing_transformations(), transformations=transformations, axes=tuple(input_axes)
        )
    else:
        raise ValueError("Not a valid labels object")

    # as explained in a comment in format.py, since coordinate transformations are not part of NGFF yet, we need to have
    # our spatialdata extension also for raster type (eventually it will be dropped in favor of pure NGFF). Until then,
    # saving the NGFF version (i.e. 0.4) is not enough, and we need to also record which version of the spatialdata
    # format we are using for raster types
    group = _get_group_for_writing_transformations()
    if ATTRS_KEY not in group.attrs:
        group.attrs[ATTRS_KEY] = {}
    attrs = group.attrs[ATTRS_KEY]
    attrs["version"] = format.spatialdata_format_version
    # triggers the write operation
    group.attrs[ATTRS_KEY] = attrs


def write_image(
    image: DataArray | DataTree,
    group: zarr.Group,
    name: str,
    format: Format = CurrentRasterFormat(),
    storage_options: JSONDict | list[JSONDict] | None = None,
    **metadata: str | JSONDict | list[JSONDict],
) -> None:
    _write_raster(
        raster_type="image",
        raster_data=image,
        group=group,
        name=name,
        format=format,
        storage_options=storage_options,
        **metadata,
    )


def write_labels(
    labels: DataArray | DataTree,
    group: zarr.Group,
    name: str,
    format: Format = CurrentRasterFormat(),
    storage_options: JSONDict | list[JSONDict] | None = None,
    label_metadata: JSONDict | None = None,
    **metadata: JSONDict,
) -> None:
    _write_raster(
        raster_type="labels",
        raster_data=labels,
        group=group,
        name=name,
        format=format,
        storage_options=storage_options,
        label_metadata=label_metadata,
        **metadata,
    )
