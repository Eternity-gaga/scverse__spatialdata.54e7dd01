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


def _read_table(zarr_store_path: str, group: zarr.Group, subgroup: zarr.
    Group, tables: dict[str, AnnData]) ->dict[str, AnnData]:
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
    for table_name in subgroup:
        table_group = subgroup[table_name]
        if "spatialdata-encoding-type" in table_group.attrs:
            table = read_anndata_zarr(os.path.join(zarr_store_path, subgroup.name, table_name))
            tables[table_name] = table
    return tables


def write_table(
    table: AnnData,
    group: zarr.Group,
    name: str,
    group_type: str = "ngff:regions_table",
    format: Format = CurrentTablesFormat(),
) -> None:
    if TableModel.ATTRS_KEY in table.uns:
        region = table.uns["spatialdata_attrs"]["region"]
        region_key = table.uns["spatialdata_attrs"].get("region_key", None)
        instance_key = table.uns["spatialdata_attrs"].get("instance_key", None)
        format.validate_table(table, region_key, instance_key)
    else:
        region, region_key, instance_key = (None, None, None)
    write_adata(group, name, table)  # creates group[name]
    tables_group = group[name]
    tables_group.attrs["spatialdata-encoding-type"] = group_type
    tables_group.attrs["region"] = region
    tables_group.attrs["region_key"] = region_key
    tables_group.attrs["instance_key"] = instance_key
    tables_group.attrs["version"] = format.spatialdata_format_version
