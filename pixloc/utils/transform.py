# Convert camera poses and metric coordinates while reusing fixed WGS84/ECEF transforms.
import torch
import pyproj
import numpy as np
from pykalman import KalmanFilter
from scipy.spatial.transform import Rotation as R
_WGS84_TO_ECEF = pyproj.Transformer.from_crs("EPSG:4326", {"proj": 'geocent', "ellps": 'WGS84', "datum": 'WGS84'}, always_xy=True)
_ECEF_TO_WGS84 = pyproj.Transformer.from_crs({"proj": 'geocent', "ellps": 'WGS84', "datum": 'WGS84'}, "EPSG:4326", always_xy=True)

PLACE_CHANGSHA = 0
def move_inputs_to_cuda(*args, device=None):

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        def move(x):
            if isinstance(x, torch.Tensor):
                return x.to(device)
            elif hasattr(x, 'to') and callable(getattr(x, 'to')): 
                return x.to(device)
            elif isinstance(x, (list, tuple)):
                return type(x)(move(i) for i in x)
            elif isinstance(x, dict):
                return {k: move(v) for k, v in x.items()}
            else:
                return x

        return tuple(move(arg) for arg in args)
def euler_angles_to_matrix_ECEF(euler_angles, trans):
    lon, lat, _ = trans
    rot_pose_in_enu = R.from_euler('xyz', euler_angles, degrees=True).as_matrix()  # ZXY 
    rot_enu_in_ecef = get_rotation_enu_in_ecef(lon, lat)
    R_c2w = np.matmul(rot_enu_in_ecef, rot_pose_in_enu)

    t_c2w = WGS84_to_ECEF(trans)


    T_render_in_ECEF_c2w = np.eye(4)
    T_render_in_ECEF_c2w[:3, :3] = R_c2w
    T_render_in_ECEF_c2w[:3, 3] = t_c2w
    return T_render_in_ECEF_c2w

def pixloc_to_osg(T_refined_c2w):
    R_c2w, t_c2w = T_refined_c2w[:3, :3], T_refined_c2w[:3, 3]
    t_c2w_wgs84 = ECEF_to_WGS84(t_c2w)
    lon, lat, _ = t_c2w_wgs84

    rot_ned_in_ecef = get_rotation_enu_in_ecef(lon, lat)

    rot_ecef_in_enu = rot_ned_in_ecef.T  #! ECEF TO WGS84 transformation

    rot_pose_in_enu = np.matmul(rot_ecef_in_enu, R_c2w)

    rot_pose_in_enu_obj = R.from_matrix(rot_pose_in_enu)
    euler_angles_in_enu = rot_pose_in_enu_obj.as_euler('xyz', degrees=True)

    R_w2c = R_c2w.T
    t_w2c = np.array(-R_w2c.dot(t_c2w))

    T_ECEF = np.concatenate((R_w2c, np.array([t_w2c]).transpose()), axis=1)


    kf_current_frame_es_pose = np.concatenate((t_c2w, euler_angles_in_enu))
    return euler_angles_in_enu, t_c2w_wgs84, T_ECEF, kf_current_frame_es_pose
def kf_predictor(observations, num_candidates = 128):

    observations = np.array(observations)
    assert observations.shape[1] == 6, "Expected input shape: (N, 6)"

    dt = 1.0  

  
    A = np.eye(12)
    for i in range(6):
        A[i, i + 6] = dt

    H = np.hstack([np.eye(6), np.zeros((6, 6))]) 

    kf = KalmanFilter(
        transition_matrices=A,
        observation_matrices=H,
        initial_state_mean=np.zeros(12),
        initial_state_covariance=np.eye(12) * 0.1,
        transition_covariance=np.eye(12) * 0.05,
        observation_covariance=np.eye(6) * 0.1
    )

    state_mean = np.zeros(12)
    state_mean[:6] = observations[0]
    state_cov = np.eye(12) * 0.1

    filtered_state_means = []
    filtered_state_covs = []
    for obs in observations:
        state_mean, state_cov = kf.filter_update(state_mean, state_cov, observation=obs)
        filtered_state_means.append(state_mean)
        filtered_state_covs.append(state_cov)

    last_mean = filtered_state_means[-1]

    next_state_mean = A @ last_mean

    most_likely_pose = next_state_mean[:6]  # [x, y, z, pitch, roll, yaw]

    euler = most_likely_pose[3:]
    t_c2w_ecef = most_likely_pose[:3]

    t_c2w_wgs84 = ECEF_to_WGS84(t_c2w_ecef)

    observations = np.vstack([observations, most_likely_pose])
    observations = observations[1:, :]
    filtered_state_means = np.array(filtered_state_means)  # (N, 12)
    # plot_kf_trajectory_save(filtered_state_means, most_likely_pose)
    # visualize_prediction(filtered_state_means, most_likely_pose, candidates)

    return observations, euler, t_c2w_wgs84

def get_rotation_enu_in_ecef(lon, lat):
    """
    @param: lon, lat Longitude and latitude in degree
    @return: 3x3 rotation matrix of heading-pith-roll ENU in ECEF coordinate system
    Reference: https://apps.dtic.mil/dtic/tr/fulltext/u2/a484864.pdf, Section 4.3, 4.1
    Reference: https://www.fossen.biz/wiley/ed2/Ch2.pdf, p29
    """

    latitude_rad = np.radians(lat)
    longitude_rad = np.radians(lon)

  
    up = np.array([
        np.cos(longitude_rad) * np.cos(latitude_rad),
        np.sin(longitude_rad) * np.cos(latitude_rad),
        np.sin(latitude_rad)
    ])

  
    east = np.array([
        -np.sin(longitude_rad),
        np.cos(longitude_rad),
        0
    ])

 
    north = np.cross(up, east)

  
    local_to_world = np.zeros((3, 3))
    local_to_world[:, 0] = east  
    local_to_world[:, 1] = north  
    local_to_world[:, 2] = up  
    return local_to_world

def ECEF_to_WGS84(pos):
    """Convert ECEF meters to longitude, latitude, and height with the cached transform."""
    xpjr, ypjr, zpjr = pos
    lon, lat, height = _ECEF_TO_WGS84.transform(xpjr, ypjr, zpjr, radians=False)
    return [lon, lat, height]
def WGS84_to_ECEF_tensor(pos, device='cuda', dtype=torch.float32):
    """
    Convert WGS84 (lon, lat, height) → ECEF (x, y, z) using PyTorch on GPU.

    Args:
        pos: Iterable of 3 elements or Tensor of shape (..., 3),
             where last dim = [lon_deg, lat_deg, height_m].
        device: 'cuda' or 'cpu'
        dtype: torch.float32 or torch.float64

    Returns:
        Tensor of shape (..., 3) = [X, Y, Z] in meters
    """
    # WGS84 constants
    a = torch.tensor(6378137.0, device=device, dtype=dtype)          # semi-major axis
    f = torch.tensor(1 / 298.257223563, device=device, dtype=dtype)  # flattening
    e2 = f * (2 - f)                                                  # first eccentricity squared

    # Pack input into tensor
    p = torch.as_tensor(pos, device=device, dtype=dtype)
    lon_deg = p[..., 0]
    lat_deg = p[..., 1]
    h       = p[..., 2]

    # to radians
    lon = lon_deg * (torch.pi / 180.0)
    lat = lat_deg * (torch.pi / 180.0)

    sin_lat = torch.sin(lat)
    cos_lat = torch.cos(lat)
    cos_lon = torch.cos(lon)
    sin_lon = torch.sin(lon)

    # Radius of curvature in the prime vertical
    N = a / torch.sqrt(1 - e2 * sin_lat * sin_lat)  # shape (...)

    # Compute ECEF
    X = (N + h) * cos_lat * cos_lon
    Y = (N + h) * cos_lat * sin_lon
    Z = (N * (1 - e2) + h) * sin_lat

    return torch.stack([X, Y, Z], dim=-1)
def WGS84_to_ECEF(pos):
    """Convert longitude, latitude, and height to ECEF meters with the cached transform."""
    lon, lat, height = pos
    xpjr, ypjr, zpjr = _WGS84_TO_ECEF.transform(lon, lat, height, radians=False)
    return [xpjr, ypjr, zpjr]


