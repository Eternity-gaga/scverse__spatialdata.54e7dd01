from __future__ import annotations

import os

import numpy as np
import zarr
from anndata import AnnData
from anndata import read_zarr as read_anndata_zarr
from anndata._io.specs import write_elem as write_adata
from ome_zarr.format import Format

from spatialdata._io.format import CurrentTablesFormat, TablesFormats, _parse_version
from spatialdata._logging import logger
from spatialdata.models import TableModel


def _read_table(
    zarr_store_path: str, group: zarr.Group, subgroup: zarr.Group, tables: dict[str, AnnData]
) -> dict[str, AnnData]:
    """
    Read in tables in the tables Zarr.group of a SpatialData Zarr store.

    Parameters
    ----------
    zarr_store_path
        The path to the Zarr store.
    group
        The parent group containing the subgroup.
    subgroup
        The subgroup containing the tables.
    tables
        A dictionary of tables.

    Returns
    -------
    The modified dictionary with the tables.
    """
    count = 0
    for table_name in subgroup:
        f_elem = subgroup[table_name]
        f_elem_store = os.path.join(zarr_store_path, f_elem.path)

        tables[table_name] = read_anndata_zarr(f_elem_store)

        f = zarr.open(f_elem_store, mode="r")
        version = _parse_version(f, expect_attrs_key=False)
        assert version is not None
        # since have just one table format, we currently read it but do not use it; if we ever change the format
        # we can rename the two _ to format and implement the per-format read logic (as we do for shapes)
        _ = TablesFormats[version]
        f.store.close()

        # # replace with format from above
        # version = "0.1"
        # format = TablesFormats[version]
        if TableModel.ATTRS_KEY in tables[table_name].uns:
            # fill out eventual missing attributes that has been omitted because their value was None
            attrs = tables[table_name].uns[TableModel.ATTRS_KEY]
            if "region" not in attrs:
                attrs["region"] = None
            if "region_key" not in attrs:
                attrs["region_key"] = None
            if "instance_key" not in attrs:
                attrs["instance_key"] = None
            # fix type for region
            if "region" in attrs and isinstance(attrs["region"], np.ndarray):
                attrs["region"] = attrs["region"].tolist()

        count += 1

    logger.debug(f"Found {count} elements in {subgroup}")
    return tables


def write_table(table: AnnData, group: zarr.Group, name: str, group_type:
    str='ngff:regions_table', format: Format=CurrentTablesFormat()) ->None:
    """Write an AnnData table to a Zarr group.
    
    Parameters
    ----------
    table
        The AnnData table to write
    group
        The parent Zarr group to write to
    name
        The name of the table within the group
    group_type
        The type attribute to set for the group
    format
        The format specification to use
    """
    # Create a subgroup for the table
    subgroup = group.create_group(name)
    
    # Write the AnnData table to the subgroup
    write_adata(subgroup, table)
    
    # Set the format version and group type attributes
    subgroup.attrs["version"] = format.version
    subgroup.attrs["type"] = group_type
