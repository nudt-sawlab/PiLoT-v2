# Load co-registered DOM/DSM rasters and verify the read-only elevation cache.
import numpy as np
import rasterio
from .coordinates import RasterSurface, load_aligned_array

def read_DSM_config(ref_dsm, ref_dom, npy_save_path):
    """Read aligned native raster grids without resampling or creating external caches."""
    surface = RasterSurface(ref_dsm)
    area = load_aligned_array(npy_save_path, surface) if npy_save_path else surface.area
    with rasterio.open(ref_dom) as dataset:
        if dataset.crs != surface.crs or dataset.shape != surface.shape or dataset.transform != surface.transform:
            raise ValueError("DOM and DSM must share CRS, affine transform, and grid dimensions")
        dom_data = dataset.read([1, 2, 3])
    heights = surface.area[surface.valid].astype(np.float64) * surface.scale + surface.offset
    area_minimum = float(np.min(heights))
    return surface.transform.to_gdal(), area, area_minimum, surface.area, surface.transform, dom_data
