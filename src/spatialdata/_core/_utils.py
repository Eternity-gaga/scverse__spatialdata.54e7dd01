from collections.abc import Iterable

from spatialdata._core.spatialdata import SpatialData


def _find_common_table_keys(sdatas: Iterable[SpatialData]) ->set[str]:
    """
    Find table keys present in more than one SpatialData object.

    Parameters
    ----------
    sdatas
        An `Iterable` of SpatialData objects.

    Returns
    -------
    A set of common keys that are present in the tables of more than one SpatialData object.
    """
    key_counts = {}
    for sdata in sdatas:
        for key in sdata.tables.keys():
            key_counts[key] = key_counts.get(key, 0) + 1
    return {key for key, count in key_counts.items() if count > 1}
