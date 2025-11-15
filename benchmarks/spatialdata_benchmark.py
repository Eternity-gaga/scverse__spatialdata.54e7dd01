# type: ignore

# Write the benchmarking functions here.
# See "Writing benchmarks" in the asv docs for more information.
import spatialdata as sd

from .utils import cluster_blobs


class MemorySpatialData:
    # TODO: see what the memory overhead is e.g. Python interpreter...
    """Calculate the peak memory usage is for artificial datasets with increasing channels."""

    def peakmem_list(self):
        sdata: sd.SpatialData = sd.datasets.blobs(n_channels=1)
        return sdata

    def peakmem_list2(self):
        sdata: sd.SpatialData = sd.datasets.blobs(n_channels=2)
        return sdata


def timeraw_import_inspect():
    """Time the import of the spatialdata module."""
    return """
    import spatialdata
    """


class TimeMapRaster:
    """Time the."""

    params = [100, 1000, 10_000]
    param_names = ["length"]

    def setup(self, length):
        self.sdata = cluster_blobs(length=length)

    def teardown(self, _):
        del self.sdata

    def time_map_blocks(self, _):
        sd.map_raster(self.sdata["blobs_image"], lambda x: x + 1)


class TimeQueries:
    params = [100, 1000, 10000], [True, False], [100, 1000]
    param_names = ['length', 'filter_table', 'n_transcripts_per_cell']

    def setup(self, length, filter_table, n_transcripts_per_cell):
        """Create test data for benchmarking queries."""
        self.sdata = cluster_blobs(length=length)
        # Additional setup for query testing if needed
        self.bbox = [0, 0, length/2, length/2]  # Example bounding box
        self.polygon = [(0, 0), (length/2, 0), (length/2, length/2), (0, length/2)]  # Example polygon

    def teardown(self, length, filter_table, n_transcripts_per_cell):
        """Clean up test data."""
        del self.sdata
        del self.bbox
        del self.polygon

    def time_query_bounding_box(self, length, filter_table, n_transcripts_per_cell):
        """Time bounding box queries on spatial data."""
        sd.query.bounding_box(self.sdata, self.bbox, filter_table=filter_table)

    def time_query_polygon_box(self, length, filter_table, n_transcripts_per_cell):
        """Time polygon queries on spatial data."""
        sd.query.polygon(self.sdata, self.polygon, filter_table=filter_table)
