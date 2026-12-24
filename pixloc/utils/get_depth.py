# Build metric ECEF points and centered pose candidates without absolute-coordinate rounding.
import torch
import numpy as np
import pyproj
import copy
import math
from pixloc.utils.transform import WGS84_to_ECEF_tensor
from scipy.spatial.transform import Rotation as R
from ..pixlib.geometry import Pose, Camera
import torch.nn.functional as F

_TRANSFORMER_CACHE = {}

def _get_cached_transformer(src_crs, dst_crs):
    """Get cached transformer."""
    key = (src_crs, dst_crs)
    transformer = _TRANSFORMER_CACHE.get(key)
    if transformer is None:
        transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        _TRANSFORMER_CACHE[key] = transformer
    return transformer

def interpolate_depth_grid(pos, depth):
    """pos: Tensor[N,2], 每行是 (i, j) 像素坐标."""

    device = depth.device
    H, W = depth.shape

    depth4 = depth.unsqueeze(0).unsqueeze(0)


    j = pos[:,1].to(device)
    i = pos[:,0].to(device)

    x = 2.0*j/(W-1) - 1.0
    y = 2.0*i/(H-1) - 1.0
    grid = torch.stack([x, y], dim=1)        # [N,2]
    grid = grid.view(1, -1, 1, 2)            # [1, N,1,2]


    sampled = F.grid_sample(
        depth4, grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    )  # [1,1,N,1]
    sampled = sampled.view(-1)               # [N]


    valid = (
        (i >= 0) & (i <= H-1) &
        (j >= 0) & (j <= W-1) &
        (sampled > 0)
    )
    ids   = valid.nonzero(as_tuple=False).view(-1)
    pos_v = pos[ids].t()                     # [2, M]
    depth_v = sampled[ids]                   # [M]

    return depth_v, pos_v, ids

def read_valid_depth(mkpts1r, depth=None, device = 'cuda'):
    """Read valid depth."""
    depth = torch.tensor(depth).to(device)
    mkpts1r = mkpts1r.float().to(device)
    mkpts1r_inter = mkpts1r[:, [1, 0]].to(device)

    depth_interpolated, _, valid = interpolate_depth_grid(mkpts1r_inter, depth)

    return depth_interpolated, valid
def generate_random_aa_and_t_cuda(
    n: int,
    min_offset_angle: float, max_offset_angle: float,
    min_offset_translation: float, max_offset_translation: float,
    device=torch.device("cuda"),
    dtype=torch.float32,
):

    """Generate random aa and t cuda."""
    axis = torch.randn(n, 3, device=device, dtype=dtype)
    axis = axis / axis.norm(dim=1, keepdim=True)  

    direction = torch.randn(n, 3, device=device, dtype=dtype)
    direction = direction / direction.norm(dim=1, keepdim=True)


    delta_angle = max_offset_angle - min_offset_angle
    angles_deg = min_offset_angle + delta_angle * torch.rand(n, device=device, dtype=dtype)
    angles_rad = angles_deg * (math.pi / 180.0)
    aa = axis * angles_rad.unsqueeze(1)  # (n, 3)


    delta_trans = max_offset_translation - min_offset_translation
    trans_mag = min_offset_translation + delta_trans * torch.rand(n, device=device, dtype=dtype)
    trans = direction * trans_mag.unsqueeze(1)  # (n, 3)
    aa[0] = 0.0
    trans[0] = 0.0
    return aa, trans

def generate_rotvecs_cuda_sym3d(
    base_pitch, base_roll, base_yaw,
    max_pitch: float, pitch_step: float,
    max_yaw:   float,   yaw_step:   float,
    max_roll:  float,  roll_step:  float,
    device:   str = 'cuda'):

    def _symmetric_range(max_val: float, step: float) -> torch.Tensor:

        if step <= 0 or max_val < 0:
            raise ValueError("step and max_val must be positive")
        if max_val == 0:
            return torch.tensor([0.0], device=device, dtype=torch.float32)


        pos = torch.arange(0.0, max_val + 1e-6, step, device=device, dtype=torch.float32)

        if pos[-1] > max_val:
            pos[-1] = max_val

        if pos.shape[0] > 1:
            pos_nonzero = pos[1:] 

            neg = (-pos_nonzero).flip(0)
            # 合并负、中、正
            return torch.cat((neg, pos[:1], pos_nonzero), dim=0)
        else:
            # 只有一个元素 0
            return pos

    pitch_vals = _symmetric_range(max_pitch, pitch_step)
    yaw_vals   = _symmetric_range(max_yaw,   yaw_step)
    roll_vals  = _symmetric_range(max_roll,  roll_step)


    P, Y, R = torch.meshgrid(
        pitch_vals, yaw_vals, roll_vals, indexing='ij'
    )  

    N = P.numel()
    P_flat = P.reshape(N)
    Y_flat = Y.reshape(N)
    R_flat = R.reshape(N)


    pitch = P_flat + base_pitch
    roll  = R_flat + base_roll
    yaw   = Y_flat + base_yaw

    return torch.stack((pitch, roll, yaw), dim=1)       # float tensor on GPU
def get_rotation_enu_in_ecef_tensor(lon, lat, device='cuda', dtype=torch.float32):
    """Compute the 3×3 ENU→ECEF rotation matrix on GPU."""

    lon_t = torch.as_tensor(lon, device=device, dtype=dtype)
    lat_t = torch.as_tensor(lat, device=device, dtype=dtype)


    lon_rad = lon_t * (torch.pi / 180.0)
    lat_rad = lat_t * (torch.pi / 180.0)


    up = torch.stack([
        torch.cos(lon_rad) * torch.cos(lat_rad),
        torch.sin(lon_rad) * torch.cos(lat_rad),
        torch.sin(lat_rad)
    ])

    east = torch.stack([
        -torch.sin(lon_rad),
         torch.cos(lon_rad),
         torch.zeros_like(lon_rad)
    ])

    north = torch.cross(up, east, dim=0)

    rot = torch.stack([east, north, up], dim=1)  # shape (3,3)
    return rot
def euler_to_rotm_batch(angles, translation, degrees=True, device='cuda'):
    # angles: (N,3) tensor representing [pitch, roll, yaw]
    """Euler to rotm batch."""
    if degrees:
        angles = angles * (torch.pi/180.0)
    p, r, y = angles.unbind(1)   # each (N,)

    # Rx (around x axis = pitch)
    zero = torch.zeros_like(p); one = torch.ones_like(p)
    Rx = torch.stack([
        torch.stack([ one, zero,    zero], dim=1),
        torch.stack([ zero, torch.cos(p), -torch.sin(p)], dim=1),
        torch.stack([ zero, torch.sin(p),  torch.cos(p)], dim=1),
    ], dim=1)  # (N,3,3)

    # Ry (around y axis = roll)
    Ry = torch.stack([
        torch.stack([ torch.cos(r), zero, torch.sin(r)], dim=1),
        torch.stack([ zero,        one,  zero      ], dim=1),
        torch.stack([-torch.sin(r), zero, torch.cos(r)], dim=1),
    ], dim=1)

    # Rz (around z axis = yaw)
    Rz = torch.stack([
        torch.stack([torch.cos(y), -torch.sin(y), zero], dim=1),
        torch.stack([torch.sin(y),  torch.cos(y), zero], dim=1),
        torch.stack([zero,          zero,         one ], dim=1),
    ], dim=1)


    lon, lat, _ = translation
    rot_enu_in_ecef = get_rotation_enu_in_ecef_tensor(lon, lat, device=device, dtype=angles.dtype)
    R_local = Rz @ Ry @ Rx                         # (N,3,3)
    R_batch = rot_enu_in_ecef.unsqueeze(0) @ R_local  # (N,3,3)
    return R_batch

def generate_translations_ecef_sym3d(
    base_translation_wgs84, 
    max_dx=0.0, dx_step=1.0,  
    max_dy=0.0, dy_step=1.0, 
    max_dz=0.0, dz_step=1.0, 
    device='cuda'
):
    """Generate translations ecef sym3d."""
    base_ecef = WGS84_to_ECEF_tensor(base_translation_wgs84, device=device, dtype=torch.float64)


    def _symmetric_range(max_val, step):
        """Symmetric range."""
        if max_val == 0 or step <= 0:
            return torch.tensor([0.0], device=device, dtype=base_ecef.dtype)
        pos = torch.arange(0.0, max_val + 1e-6, step, device=device, dtype=base_ecef.dtype)
        if pos[-1] > max_val:
            pos[-1] = max_val
        if pos.shape[0] > 1:
            pos_nonzero = pos[1:]
            neg = (-pos_nonzero).flip(0)
            return torch.cat((neg, pos[:1], pos_nonzero), dim=0)
        return pos

    dx_vals = _symmetric_range(max_dx, dx_step)
    dy_vals = _symmetric_range(max_dy, dy_step)
    dz_vals = _symmetric_range(max_dz, dz_step)


    DX, DY, DZ = torch.meshgrid(dx_vals, dy_vals, dz_vals, indexing='ij')


    translations_ecef = torch.stack([
        DX.flatten() + base_ecef[0],
        DY.flatten() + base_ecef[1],
        DZ.flatten() + base_ecef[2]
    ], dim=1)

    return translations_ecef  # [M, 3]

def euler_angles_to_matrix_ECEF_batch_with_translations(
    euler_angles,
    translations_ecef,
    base_translation_wgs84,
    device='cuda'
):
    """Euler angles to matrix ECEF batch with translations."""
    euler_angles = torch.as_tensor(euler_angles, device=device, dtype=torch.float64)
    translations_ecef = torch.as_tensor(translations_ecef, device=device, dtype=torch.float64)
    base_translation_wgs84 = torch.as_tensor(base_translation_wgs84, device=device, dtype=torch.float64)

    N = euler_angles.shape[0]
    M = translations_ecef.shape[0]


    R_batch = euler_to_rotm_batch(euler_angles, base_translation_wgs84, degrees=True, device=device)  # (N, 3, 3)


    R_expanded = R_batch.unsqueeze(1).expand(N, M, 3, 3).reshape(N * M, 3, 3)
    t_expanded = translations_ecef.unsqueeze(0).expand(N, M, 3).reshape(N * M, 3)


    T = torch.eye(4, device=device, dtype=torch.float64).unsqueeze(0).repeat(N * M, 1, 1)
    T[:, :3, :3] = R_expanded
    T[:, :3, 3] = t_expanded

    return T  # (N*M, 4, 4)
def preprocess_param_cuda(camera, pose, device='cuda'):
    # pose: torch tensor (4,4) or (N,4,4)
    """Preprocess param cuda."""
    pose = pose.to(device)
    pose[..., 0:3, 1] *= -1
    pose[..., 0:3, 2] *= -1



    return camera, pose

def get_3D_samples_v3(mkpts_r, depth_mat, T_c2w, camera, euler_angles, translation,  query_euler_angles, query_translation, last_frame_info = {}, origin = None, device = 'cuda', num_init_pose = 32, T_query_in_ECEF_c2w = None, mul = None, map_crs="EPSG:4547"):
    """Build float64 metric geometry beside pyproj, then transfer the centered outputs once."""
    output_device = torch.device(device)
    device = torch.device('cpu')
    if torch.is_tensor(mkpts_r):
        mkpts_r = mkpts_r.cpu()
    if torch.is_tensor(depth_mat):
        depth_mat = depth_mat.cpu()
    if torch.is_tensor(T_c2w):
        T_c2w = T_c2w.cpu()
    if torch.is_tensor(origin):
        origin = origin.to(device=device, dtype=torch.float64)
    camera = camera.cpu()

    query_euler_angles_batch = generate_rotvecs_cuda_sym3d(
        base_pitch=query_euler_angles[0],
        base_roll=query_euler_angles[1],
        base_yaw=query_euler_angles[2],
        max_pitch=0.0, pitch_step=2.0,
        max_yaw=10.0, yaw_step=2.0,
        max_roll=0.0, roll_step=2.0, device=device
    )


    translations_ecef_batch = generate_translations_ecef_sym3d(
        base_translation_wgs84=query_translation,
        max_dx=10.0, dx_step=2.0, 
        max_dy=10.0, dy_step=2.0,  
        max_dz=0.0, dz_step=2.0,  
        device=device
    )

    query_T_c2w = euler_angles_to_matrix_ECEF_batch_with_translations(
        euler_angles=query_euler_angles_batch,
        translations_ecef=translations_ecef_batch,
        base_translation_wgs84=query_translation,  
        device=device
    )

    query_T_c2w[:, :3, 1] = -query_T_c2w[:, :3, 1]
    query_T_c2w[:, :3, 2] = -query_T_c2w[:, :3, 2]

    min_offset_angle = 0.0
    max_offset_angle = 0.0
    min_offset_translation = 0.0
    max_offset_translation = 0.0


    render_T_original_ecef = T_c2w[:3, 3].copy() if isinstance(T_c2w, np.ndarray) else T_c2w[:3, 3].clone()

    render_camera, render_T = preprocess_param_cuda(copy.deepcopy(camera), copy.deepcopy(T_c2w), device=device)
    cx, cy = render_camera.c
    fx, fy = render_camera.f
    render_K = torch.tensor([[fx, 0, cx],[0, fy, cy], [0, 0, 1]], device=device)
    K_c2w = render_K.inverse()
    render_T = torch.as_tensor(render_T, device=device)


    if mkpts_r is not None:
        mkpts_r = torch.as_tensor(mkpts_r, device=device)


    use_precomputed_points = True

    if use_precomputed_points:
        points3d = torch.as_tensor(depth_mat, device=device, dtype=torch.float64)
        if points3d.dim() == 3:
            points3d = points3d.view(-1, 3)


        valid = torch.isfinite(points3d).all(dim=1)

        points3d = points3d[valid]


        if mkpts_r is not None:

             # [1, 1, 500, 2] -> [500, 2]
             mkpts_r = mkpts_r.view(-1, 2)


             mkpts_r = mkpts_r[valid]

        if points3d.numel() == 0:

            print("Warning: No valid 3D points in get_3D_samples_v3")
            Points_3D_ECEF = torch.empty((0, 3), device=device)
        else:

            transformer_to_ecef = _get_cached_transformer(pyproj.CRS(map_crs).to_3d().to_wkt(), "EPSG:4978")
            points3d_np = points3d.detach().cpu().numpy()
            X, Y, Z = transformer_to_ecef.transform(
                points3d_np[:, 0], points3d_np[:, 1], points3d_np[:, 2]
            )
            points3d_ecef_np = np.column_stack((X, Y, Z))
            Points_3D_ECEF = torch.as_tensor(
                points3d_ecef_np, device=device, dtype=torch.float64
            )

    else:

        if mkpts_r is None:
            raise ValueError("mkpts_r cannot be None when not using precomputed points")
        depth, valid = read_valid_depth(mkpts_r, depth=depth_mat, device=device)
        Points_3D_ECEF = get_Points3D_torch_cuda(
            depth,
            render_T[:3, :3],
            render_T[:3, 3],
            K_c2w,
            mkpts_r[valid])

    if mul is not None:
        Points_3D_ECEF = Points_3D_ECEF * mul
        render_T[:3, 3] = render_T[:3, 3] * mul
        max_offset_translation = max_offset_translation * mul
        if origin is not None:
            origin = origin * mul
        query_T_c2w[:, :3, 3] = query_T_c2w[:, :3, 3] * mul


    if origin is None:

        if Points_3D_ECEF.shape[0] > 0:
            origin = Points_3D_ECEF[0]
        else:
            origin = torch.tensor([0., 0., 0.], device=device)

    Points_3D_ECEF_origin = Points_3D_ECEF - origin


    render_T[:3, 3] -= origin

    render_T_c2w = Pose.from_Rt(render_T[:3, :3], render_T[:3, 3])
    T_render = render_T_c2w.inv()

    query_T_c2w[:, :3, 3] -= origin
    T_query = Pose.from_Rt(query_T_c2w[:, :3, :3], query_T_c2w[:, :3, 3]).inv() # w2c


    center = True
    if center and Points_3D_ECEF_origin.shape[0] > 0:
        points3D_total = Points_3D_ECEF_origin
        points_max = points3D_total.max(dim=0)[0]
        points_min = points3D_total.min(dim=0)[0]
        points_size = points_max - points_min
        dd = points_min + points_size / 2
        Points_3D_ECEF_origin_center = points3D_total - dd


        tt = T_render.t + T_render.R @ dd
        T_render = Pose.from_Rt(T_render.R, tt)

        tt = T_query.t + T_query.R @ dd
        T_query = Pose.from_Rt(T_query.R, tt)
    else:
        Points_3D_ECEF_origin_center = Points_3D_ECEF_origin
        dd = torch.tensor([0., 0., 0.], device=device)


    if 'candidate_poses' not in last_frame_info.keys():
        T_query_c2w_obj = T_query.inv()

        num_candidates = query_T_c2w.shape[0]
        random_aa, random_t = generate_random_aa_and_t_cuda(
            n = num_candidates,
            min_offset_angle = min_offset_angle,
            max_offset_angle = max_offset_angle,
            min_offset_translation = min_offset_translation,
            max_offset_translation = max_offset_translation, device=device, dtype=T_query.R.dtype
        )
        random_pose = Pose.from_aa(random_aa, random_t)
        initial_poses = T_query_c2w_obj @ random_pose
        initial_poses_w2c = initial_poses.inv()

    render_T_original_ecef_tensor = torch.as_tensor(render_T_original_ecef, device=device, dtype=torch.float64)
    results = (Points_3D_ECEF_origin_center.float(), T_render.float(), initial_poses_w2c.float(), dd, mkpts_r, render_T_original_ecef_tensor)
    return tuple(value.to(output_device) if value is not None else None for value in results)
def generate_render_camera(camera):
    """Generate render camera."""
    if len(camera) == 5:
        image_width_px, image_height_px, sensor_width_mm, sensor_height_mm, f_mm = camera

        focal_ratio_x = f_mm / sensor_width_mm
        focal_ratio_y = f_mm / sensor_height_mm

        fx = image_width_px * focal_ratio_x
        fy = image_height_px * focal_ratio_y


        cx = image_width_px / 2
        cy = image_height_px / 2
    elif len(camera) == 7:
        image_width_px, image_height_px, cx, cy, sensor_width_mm, sensor_height_mm, f_mm = camera

        focal_ratio_x = f_mm / sensor_width_mm
        focal_ratio_y = f_mm / sensor_height_mm

        fx = image_width_px * focal_ratio_x
        fy = image_height_px * focal_ratio_y
    elif len(camera) == 8:
        image_width_px, image_height_px, cx, cy, sensor_width_mm, sensor_height_mm, fx_mm, fy_mm = camera

        focal_ratio_x = fx_mm / sensor_width_mm
        focal_ratio_y = fy_mm / sensor_height_mm

        fx = image_width_px * focal_ratio_x
        fy = image_height_px * focal_ratio_y
    elif len(camera) == 6:
        image_width_px, image_height_px, cx, cy, fx, fy= camera

        focal_ratio_x = fx / image_width_px
        focal_ratio_y = fy / image_height_px

        fx = image_width_px * focal_ratio_x
        fy = image_height_px * focal_ratio_y
    camera_param = {
    'model': 'PINHOLE',
    'width': image_width_px,
    'height': image_height_px,
    'params': np.array([fx, fy, cx, cy])}
    cams = Camera.from_colmap(camera_param)

    return cams
def get_Points3D_torch_cuda(depth, R, t, K, points):
    """Get Points3D torch cuda."""

    if points.shape[-1] != 3:
        points_2D = torch.cat([points, torch.ones_like(points[:, :1])], dim=-1)
        points_2D = points_2D.T
    else:
        points_2D = points.T


    t = t.unsqueeze(1) 
    t = t.repeat(1, points_2D.size(-1))  


    points_2D = points_2D.float()
    K = K.float()
    R = R.float()
    depth = depth.float()
    t = t.float()


    Points_3D = R @ (K @ (depth * points_2D)) + t

    return Points_3D.T

def zero_pad(size, image):

    """Zero pad."""
    h, w = image.shape[:2]

    target = max(size, h, w)
    padded = np.zeros((target, target)+image.shape[2:], dtype=image.dtype)
    padded[:h, :w] = image

    return padded
