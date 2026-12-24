# Crop native DOM/DSM grids while preserving float64 pixel-to-world correspondence.
import numpy as np

import os
import cv2

def crop_dsm_dom_point(DSM_path, pose, ref_npy_path, geotransform, dom_data, dsm_data, dsm_transform,
                 K, pose_w2c, image_points, area_minZ, ray_area, ray_area_minZ,
                 crop_padding=10, locator=None, output_size=None):
    """Crop camera footprint using ECEF intersections and native continuous pixel indices."""
    if locator is None:
        from .ray_casting import TargetLocation
        locator = TargetLocation({"ray_casting": {}}, use_dsm=False)

    control_pixels, world_points = locator.predict_points_alt(
        DSM_path, pose, ref_npy_path, geotransform, K,
        ray_area, ray_area_minZ, num_sample=4000,
        object_pixel_coords_list=image_points, return_control_pixels=True
    )
    surface = locator.surface
    columns, rows = surface.convert_to_pixels(world_points[:, 0], world_points[:, 1])
    dsm_indices = np.column_stack([rows, columns])
    dsm_height, dsm_width = dsm_data.shape

    row_min = max(int(np.floor(min(rows))) - crop_padding, 0)
    row_max = min(int(np.ceil(max(rows))) + crop_padding + 1, dsm_height)
    col_min = max(int(np.floor(min(columns))) - crop_padding, 0)
    col_max = min(int(np.ceil(max(columns))) + crop_padding + 1, dsm_width)

    if row_max <= row_min or col_max <= col_min:
        raise ValueError("Camera footprint does not overlap map")
    dsm_poly_local = []
    for r, c in dsm_indices:
        dsm_poly_local.append([c - col_min, r - row_min])
    dsm_poly_local = np.array(dsm_poly_local, dtype=np.float32)

    width_top = np.linalg.norm(dsm_poly_local[1] - dsm_poly_local[0])
    width_bottom = np.linalg.norm(dsm_poly_local[2] - dsm_poly_local[3])
    height_left = np.linalg.norm(dsm_poly_local[3] - dsm_poly_local[0])
    height_right = np.linalg.norm(dsm_poly_local[2] - dsm_poly_local[1])
    out_w = max(int(round(max(width_top, width_bottom))), 1)
    out_h = max(int(round(max(height_left, height_right))), 1)
    if output_size is not None:
        out_w, out_h = (int(value) for value in output_size)

    dst_corners = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ], dtype=np.float32)

    destination = dst_corners
    if not np.array_equal(control_pixels, image_points):
        image_size = np.max(np.asarray(image_points), axis=0)
        destination = (control_pixels * np.array([out_w - 1, out_h - 1]) / image_size).astype(np.float32)
        provisional = cv2.getPerspectiveTransform(dsm_poly_local, destination)
        footprint = np.column_stack([dst_corners, np.ones(4)]) @ np.linalg.inv(provisional).T
        footprint = footprint[:, :2] / footprint[:, 2:]
        footprint += [col_min, row_min]
        col_min = max(int(np.floor(footprint[:, 0].min())) - crop_padding, 0)
        col_max = min(int(np.ceil(footprint[:, 0].max())) + crop_padding + 1, dsm_width)
        row_min = max(int(np.floor(footprint[:, 1].min())) - crop_padding, 0)
        row_max = min(int(np.ceil(footprint[:, 1].max())) + crop_padding + 1, dsm_height)
        if row_max <= row_min or col_max <= col_min:
            raise ValueError("Camera footprint does not overlap map")
        dsm_poly_local = np.column_stack([columns - col_min, rows - row_min]).astype(np.float32)
    H = cv2.getPerspectiveTransform(dsm_poly_local, destination)
    dom_crop = dom_data[:, row_min:row_max, col_min:col_max]

    dom_hwc = np.transpose(dom_crop, (1, 2, 0))
    dom_warp = cv2.warpPerspective(dom_hwc, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    dom_warp = np.transpose(dom_warp, (2, 0, 1))

    output_columns, output_rows = np.meshgrid(np.arange(out_w), np.arange(out_h))
    inverse = np.linalg.inv(H)
    homogeneous = np.stack([output_columns, output_rows, np.ones_like(output_columns)], axis=-1) @ inverse.T
    source_columns = homogeneous[..., 0] / homogeneous[..., 2] + col_min
    source_rows = homogeneous[..., 1] / homogeneous[..., 2] + row_min
    x_warp, y_warp = surface.convert_to_map(source_columns, source_rows)
    dsm_warp = surface.sample_pixels(source_columns, source_rows)
    xyz = np.stack([x_warp, y_warp, dsm_warp], axis=-1)
    dsm_indices = [(col, row) for row, col in dsm_indices]
    return dom_warp, xyz, np.array(dsm_indices), world_points.tolist(), min(out_w, out_h)

def generate_ref_map(DSM_path, pose, ref_npy_path, geotransform, query_intrinsics, query_poses, name,
                     area_minZ, dsm_data, dsm_transform, dom_data, ref_rgb_path, ref_depth_path,
                     ray_area, ray_area_minZ, crop_padding=2, save_to_disk=True,
                     locator=None, camera_size=None):

    """Generate the reference image and matching native-CRS surface coordinates."""
    K_w2c = query_intrinsics
    pose_w2c = query_poses
    output_img_path = os.path.join(ref_rgb_path, f'{name}_dom.png')
    output_npy_path = os.path.join(ref_depth_path, f'{name}_dsm.npy')
    width, height = camera_size if camera_size is not None else (K_w2c[0,2]*2, K_w2c[1,2]*2)
    image_points = [(0, 0), (width-1, 0), (width-1, height-1), (0, height-1)]

    dom_crop, point_cloud_crop, dsm_indices, world_coords, min_shape = crop_dsm_dom_point(
        DSM_path, pose, ref_npy_path, geotransform,
        dom_data, dsm_data, dsm_transform,
        K_w2c, pose_w2c, image_points, area_minZ, ray_area, ray_area_minZ, crop_padding,
        locator=locator, output_size=camera_size
    )

    cropped_dom_img_uint8 = np.clip(dom_crop, 0, 255).astype(np.uint8)

    if cropped_dom_img_uint8.shape[0] == 3:
        cropped_dom_img_uint8 = np.transpose(cropped_dom_img_uint8, (1, 2, 0))

    if save_to_disk:
        from PIL import Image
        Image.fromarray(cropped_dom_img_uint8).save(output_img_path)
        np.save(output_npy_path, point_cloud_crop)

    data = {
            'imgr_name':name+'_dom',
            'exr_name':name+'_dsm',
            'min_shape': min_shape,
            'dom_crop': cropped_dom_img_uint8,
            'point_cloud_crop': point_cloud_crop,
        }
    return data
