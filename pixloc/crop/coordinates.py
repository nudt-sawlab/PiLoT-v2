# Read raster geometry and sample metric heights without changing source maps.
from pathlib import Path
import numpy as np
import pyproj
import rasterio
from scipy.ndimage import map_coordinates

class RasterSurface:
    def __init__(self, path, area=None):
        """Load native CRS, pixel geometry, and unmodified DSM elevations."""
        with rasterio.open(path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"Missing raster CRS: {path}")
            self.crs = pyproj.CRS(dataset.crs)
            self.transform = dataset.transform
            self.shape = dataset.shape
            self.nodata = dataset.nodata
            self.area = dataset.read(1) if area is None else area
            self.scale = dataset.scales[0]
            self.offset = dataset.offsets[0]
        if self.area.shape != self.shape:
            raise ValueError(f"DSM array shape differs from GeoTIFF: {path}")
        self.valid = np.isfinite(self.area)
        if self.nodata is not None:
            self.valid &= self.area != self.nodata
        if not np.any(self.valid):
            raise ValueError(f"DSM contains no valid elevations: {path}")
        self.to_map = pyproj.Transformer.from_crs(4979, self.crs.to_3d(), always_xy=True)
        self.to_ecef = pyproj.Transformer.from_crs(self.crs.to_3d(), 4978, always_xy=True)
        self.from_ecef = pyproj.Transformer.from_crs(4978, self.crs.to_3d(), always_xy=True)
        self.to_wgs84 = pyproj.Transformer.from_crs(self.crs.to_3d(), 4979, always_xy=True)
        self.minimum = float(np.min(self.area[self.valid])) * self.scale + self.offset

    def convert_to_pixels(self, x, y):
        """Convert map coordinates to continuous array indices at pixel centers."""
        columns, rows = ~self.transform * (np.asarray(x), np.asarray(y))
        return np.asarray(columns) - 0.5, np.asarray(rows) - 0.5

    def convert_to_map(self, columns, rows):
        """Convert array indices to map coordinates using all affine coefficients."""
        return self.transform * (np.asarray(columns) + 0.5, np.asarray(rows) + 0.5)

    def sample_pixels(self, columns, rows):
        """Interpolate elevations in float64 and reject nodata or out-of-bounds footprints."""
        columns, rows = np.broadcast_arrays(columns, rows)
        coordinates = np.stack([rows, columns])
        heights = map_coordinates(self.area, coordinates, order=1, output=np.float64,
                                  mode='constant', cval=np.nan, prefilter=False)
        coverage = map_coordinates(self.valid, coordinates, order=1, output=np.float64,
                                   mode='constant', cval=0.0, prefilter=False)
        heights = np.where(coverage >= 1.0 - 1e-12, heights * self.scale + self.offset, np.nan)
        return heights

    def sample_map(self, x, y):
        """Sample metric DSM elevations at native map coordinates."""
        return self.sample_pixels(*self.convert_to_pixels(x, y))

    def sample_map_gradient(self, x, y):
        """Differentiate the same bilinear height interpolant in native map units."""
        columns, rows = self.convert_to_pixels(x, y)
        heights = self.sample_pixels(columns, rows)
        finite = np.isfinite(columns) & np.isfinite(rows)
        columns_safe = np.where(finite, columns, 0).clip(0, self.shape[1] - 1)
        rows_safe = np.where(finite, rows, 0).clip(0, self.shape[0] - 1)
        left = np.floor(columns_safe).astype(int)
        top = np.floor(rows_safe).astype(int)
        right = np.minimum(left + 1, self.shape[1] - 1)
        bottom = np.minimum(top + 1, self.shape[0] - 1)
        fraction_x = columns_safe - left
        fraction_y = rows_safe - top
        h00 = self.area[top, left].astype(np.float64)
        h10 = self.area[top, right].astype(np.float64)
        h01 = self.area[bottom, left].astype(np.float64)
        h11 = self.area[bottom, right].astype(np.float64)
        derivative_column = ((h10 - h00) * (1 - fraction_y) + (h11 - h01) * fraction_y) * self.scale
        derivative_row = ((h01 - h00) * (1 - fraction_x) + (h11 - h10) * fraction_x) * self.scale
        inverse = ~self.transform
        derivative_x = derivative_column * inverse.a + derivative_row * inverse.d
        derivative_y = derivative_column * inverse.b + derivative_row * inverse.e
        return heights, np.stack([derivative_x, derivative_y], axis=-1)

    def sample_wgs84(self, points):
        """Use longitude and latitude only for lookup and return elevations in meters."""
        points = np.asarray(points, dtype=np.float64)
        x, y, _ = self.to_map.transform(points[..., 0], points[..., 1], points[..., 2])
        return self.sample_map(x, y)

def load_aligned_array(path, surface):
    """Verify every cached NPY value against the original GeoTIFF without writing either."""
    area = np.load(Path(path), mmap_mode='r')
    if area.shape != surface.shape or area.dtype != surface.area.dtype:
        raise ValueError(f"NPY grid or dtype differs from DSM: {path}")
    for row in range(0, area.shape[0], 256):
        if not np.array_equal(area[row:row + 256], surface.area[row:row + 256], equal_nan=True):
            raise ValueError(f"NPY values differ from DSM at row {row}: {path}")
    return area
