# Intersect camera rays with native DSM grids using float64 ECEF geometry.
import numpy as np
from typing import Dict
from .coordinates import RasterSurface
from ..utils.transform import euler_angles_to_matrix_ECEF

class TargetLocation:
    def __init__(self, config: Dict, use_dsm=False):
        """Initialize cached camera intrinsics and an optional read-only DSM surface."""
        self.config = config
        self._k_inv_cache = {}
        self.surface = None
        if use_dsm:
            self.surface = RasterSurface(config['ray_casting']['DSM_path'])

    def _get_k_inv(self, matrix):
        """Cache camera inverse intrinsics in float64."""
        matrix = np.asarray(matrix, dtype=np.float64)
        key = matrix.tobytes()
        if key not in self._k_inv_cache:
            self._k_inv_cache[key] = np.linalg.inv(matrix)
        return self._k_inv_cache[key]

    def build_camera_to_world(self, pose):
        """Use the same ENU attitude and camera axes as the localization frontend."""
        longitude, latitude, altitude, roll, pitch, yaw = pose
        matrix = euler_angles_to_matrix_ECEF([pitch, roll, yaw], [longitude, latitude, altitude])
        matrix[:3, 1:3] *= -1
        return matrix

    def evaluate_ray_heights(self, center, directions, distances):
        """Evaluate ray-point height minus DSM height in meters along ECEF rays."""
        points = center + directions * distances[..., None]
        x, y, heights = self.surface.from_ecef.transform(points[..., 0], points[..., 1], points[..., 2])
        terrain = self.surface.sample_map(x, y)
        return np.asarray(heights) - terrain

    def intersect_rays(self, matrix, pose, pixels, num_sample=4000, allow_missing=False):
        """Find the first valid terrain crossing and refine it along each metric ray."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        camera = self.build_camera_to_world(pose)
        center = camera[:3, 3]
        camera_rays = np.column_stack([pixels, np.ones(len(pixels))]) @ self._get_k_inv(matrix).T
        directions = camera_rays @ camera[:3, :3].T
        _, _, altitude = pose[:3]
        longitude, latitude = np.deg2rad(pose[:2])
        up = np.array([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
        down_component = -(directions @ up)
        if np.any(down_component <= 0):
            raise ValueError("Crop camera footprint includes rays above the horizon")
        far_distances = (altitude - self.surface.minimum + 100.0) / down_component
        distances = np.linspace(0.0, 1.0, num_sample)[None, :] * far_distances[:, None]
        residuals = self.evaluate_ray_heights(center, directions[:, None, :], distances)
        crossing = (residuals[:, :-1] >= 0) & (residuals[:, 1:] <= 0)
        valid = np.any(crossing, axis=1)
        if not allow_missing and not np.all(valid):
            raise ValueError("Camera footprint has no valid DSM intersection")
        indices = np.argmax(crossing, axis=1)
        batch = np.arange(len(pixels))
        lower = distances[batch, indices]
        upper = distances[batch, indices + 1]
        for _ in range(32):
            middle = (lower + upper) * 0.5
            residuals = self.evaluate_ray_heights(center, directions, middle)
            if not allow_missing and not np.all(np.isfinite(residuals)):
                raise ValueError("DSM nodata inside a ray intersection bracket")
            valid &= np.isfinite(residuals)
            lower = np.where(residuals > 0, middle, lower)
            upper = np.where(residuals > 0, upper, middle)
        points = center + directions * ((lower + upper) * 0.5)[:, None]
        x, y, height = self.surface.from_ecef.transform(points[:, 0], points[:, 1], points[:, 2])
        return np.where(valid[:, None], np.column_stack([x, y, height]), np.nan)

    def intersect_crop_controls(self, matrix, pose, pixels, num_sample=4000):
        """Use nearby valid rays as homography controls without inventing missing terrain."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2).copy()
        points = self.intersect_rays(matrix, pose, pixels, num_sample, allow_missing=True)
        missing = ~np.isfinite(points).all(axis=1)
        if not np.any(missing):
            return pixels, points
        fractions = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2])
        center = pixels.mean(axis=0)
        probes = pixels[missing, None, :] + fractions[None, :, None] * (center - pixels[missing, None, :])
        hits = self.intersect_rays(matrix, pose, probes.reshape(-1, 2), num_sample, allow_missing=True)
        hits = hits.reshape(-1, len(fractions), 3)
        valid = np.isfinite(hits).all(axis=2)
        if not np.all(np.any(valid, axis=1)):
            raise ValueError("Camera footprint lacks valid DSM support near its crop controls")
        selected = np.argmax(valid, axis=1)
        batch = np.arange(len(selected))
        pixels[missing] = probes[batch, selected]
        points[missing] = hits[batch, selected]
        return pixels, points

    def predict_points_alt(self, DSM_path, pose, ref_npy_path, geotransform, matrix,
                           ray_area, ray_area_minZ, num_sample, object_pixel_coords_list,
                           return_control_pixels=False):
        """Return metric ray intersections expressed in the DSM native map CRS."""
        if self.surface is None:
            self.surface = RasterSurface(DSM_path, area=ray_area)
        if return_control_pixels:
            return self.intersect_crop_controls(matrix, pose, object_pixel_coords_list, num_sample)
        return self.intersect_rays(matrix, pose, object_pixel_coords_list, num_sample)
