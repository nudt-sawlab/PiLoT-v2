
import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)    
import os
import queue
import glob
import cv2
import shutil
import argparse
import numpy as np
from pixloc.pixlib.geometry import Camera, Pose
from pixloc.utils.eval import evaluate, euler_angles_to_matrix_ECEF_w2c
from pixloc.utils.get_depth import get_3D_samples_v3, generate_render_camera
from pixloc.utils.transform import euler_angles_to_matrix_ECEF, WGS84_to_ECEF, ECEF_to_WGS84
from pixloc.pixlib.datasets.view import read_image_list
import yaml
import copy
import logging
import torch
from multiprocessing import Queue, Event
from pixloc.crop.proj2map import generate_ref_map
from pixloc.crop.utils import read_DSM_config
import rasterio

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(processName)s] %(message)s",
    datefmt="%H:%M:%S")
'''
1. config init rot, init translation, datapath
'''
def get_init(pose_file):
    """Get init."""
    with open(pose_file, 'r') as file:
        for line in file:
            # Remove leading/trailing whitespace and split the line
            parts = line.strip().split()
            if parts:  
                lon, lat, alt, roll, pitch, yaw = map(float, parts[1: ])
              
                euler_angles = [pitch, roll, yaw]
                translation = [lon, lat, alt]
                origin = WGS84_to_ECEF(translation)
                break
    return euler_angles, translation, origin
def load_poses(pose_file, origin = None):
    """Load poses from the pose file."""
    pose_dict = {}
    translation_list = []
    euler_angles_list = []
    name_list = []
    init_euler = None
    init_trans = None
    with open(pose_file, 'r') as file:
        for line in file:
            # Remove leading/trailing whitespace and split the line
            parts = line.strip().split()
            if parts:  # Ensure the line is not empty
            
                lon, lat, alt, roll, pitch, yaw = map(float, parts[1: ])
                translation_list.append([lon, lat, alt])
                euler_angles_list.append([pitch, roll, yaw])
                if '_' not in parts[0]:
                    name = parts[0][:-4] +'_0.png'
                else:
                    name = parts[0]
                name_list.append(name)
                euler_angles = [pitch, roll, yaw]
                translation = [lon, lat, alt]
                T_in_ECEF_c2w = euler_angles_to_matrix_ECEF(euler_angles, translation)
                pose_dict[name] = {}
                pose_dict[name]['T_w2c_4x4'] = copy.deepcopy(T_in_ECEF_c2w)
                T_in_ECEF_c2w[:3, 1] = -T_in_ECEF_c2w[:3, 1]  
                T_in_ECEF_c2w[:3, 2] = -T_in_ECEF_c2w[:3, 2] 
                T_in_ECEF_c2w[:3, 3] -= origin  # t_c2w - origin
                render_T_w2c = np.eye(4)
                render_T_w2c[:3, :3] = T_in_ECEF_c2w[:3, :3].T
                render_T_w2c[:3, 3] = -T_in_ECEF_c2w[:3, :3].T @ T_in_ECEF_c2w[:3, 3]

                pose_dict[name]['euler'] = [pitch, roll, yaw]
                pose_dict[name]['trans'] = [lon, lat, alt]

                render_T_w2c = Pose.from_Rt(render_T_w2c[:3, :3], render_T_w2c[:3, 3])
                pose_dict[name]['T_w2c'] = render_T_w2c.to_flat()
    return pose_dict
def process_map_crop(ref_DSM_path, pose_data, ref_npy_path, name, map_data_pack, paths_pack,
                     ray_area, ray_area_minZ, locator=None, camera_matrix=None, camera_size=None):     

    geotransform, area, area_minZ, dsm_data, dsm_trans, dom_data = map_data_pack
    ref_rgb_path, ref_depth_path = paths_pack

    if camera_matrix is None:
        raise ValueError("Crop requires the reference camera intrinsics")

    data = generate_ref_map(
        ref_DSM_path, pose_data,
        ref_npy_path, geotransform,
        camera_matrix,
        None,
        name,
        area_minZ,
        dsm_data,
        dsm_trans,
        dom_data,
        ref_rgb_path,
        ref_depth_path,
        ray_area,
        ray_area_minZ,
        crop_padding=0,
        save_to_disk=False,
        locator=locator,
        camera_size=camera_size,
    )
    return data

class DualProcessTask:
    def __init__(self, config, init_euler = None, init_trans = None, name = None):

        """Init  ."""
        self.task_q   = Queue(maxsize=2)     
        self.pose_q   = Queue(maxsize=3)   
        self.stop_evt = Event()
        self.render_config = config["render_config"]
        default_confs = config["default_confs"]
        self.random_seed = default_confs.get("random_seed")
        self.map_config = config["map_config"]
        with rasterio.open(self.map_config["ref_DSM_path"]) as dataset:
            self.map_crs = dataset.crs.to_wkt()
        self.conf = default_confs['from_render_test'] # from_render_test

        folder_path = default_confs['dataset_path']
        dataset_name = default_confs['dataset_name']
        output_name = default_confs['dataset_name']


        if name is not None:
            dataset_name = name
            output_name = name

        self.refine_conf = default_confs['refine']
        self.mul = self.refine_conf['mul']

        output_folder = default_confs.get("output_folder", "outputs")
        if not os.path.isabs(output_folder):
            output_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_folder)

        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        pre_path = os.path.join(output_folder, "preprocessed")
        depth_txt_folder = default_confs['depth_txt_folder']
        angle_txt_folder = default_confs['angle_txt_folder']

        self.outputs = os.path.join(output_folder, output_name)
        self.pre_path = os.path.join(pre_path, output_name)
        self.depth_txt_path = os.path.join(depth_txt_folder, output_name + ".txt")
        self.angle_txt_path = os.path.join(angle_txt_folder, output_name + ".txt")
        if not os.path.exists(self.outputs):
            os.makedirs(self.outputs)
        else:
            shutil.rmtree(self.outputs)
            os.makedirs(self.outputs)
        if not os.path.exists(self.pre_path):
            os.makedirs(self.pre_path)
        else:
            shutil.rmtree(self.pre_path)
            os.makedirs(self.pre_path)

        self.estimated_pose = os.path.join(output_folder, output_name +'.txt') 

        self.gt_pose = os.path.join(folder_path, 'poses', dataset_name +'.txt') #

        self.last_frame_info = {}
        self.last_frame_info['observations'] = []
        self.last_frame_info['refine_conf'] = self.refine_conf
        self.gt_reset_report = os.path.join(self.outputs, "gt_reset_report.txt")


        self.name_q = None
        # camera
        self.query_resize_ratio = default_confs['cam_query']['width'] / default_confs['cam_query']['max_size']
        fx, fy, cx, cy = default_confs['cam_query']['params']
        w, h = default_confs['cam_query']['width'], default_confs['cam_query']['height']

        raw_query_camera = np.array([w, h, cx, cy, fx, fy])
        self.render_camera_osg = raw_query_camera / self.query_resize_ratio

        default_confs['cam_query']['params']  = np.array(default_confs['cam_query']['params']) / self.query_resize_ratio
        default_confs['cam_query']['width'], default_confs['cam_query']['height'] = default_confs['cam_query']['width'] / self.query_resize_ratio, default_confs['cam_query']['height']/self.query_resize_ratio
        cam_query = default_confs["cam_query"]
        self.query_camera = Camera.from_colmap(cam_query) #! 2.

        img_path = os.path.join(folder_path, 'images', dataset_name)
        self.img_list = glob.glob(img_path + "/*.png") + glob.glob(img_path + "/*.jpg") + glob.glob(img_path + "/*.JPG")
        self.img_list = sorted(self.img_list, key=lambda x: int(x.split('/')[-1].split('.')[0]))
        if default_confs.get("max_frames") is not None:
            self.img_list = self.img_list[:default_confs["max_frames"]]
        # self.img_list = self.img_list[:1]
        self.query_list = read_image_list(self.img_list, scale = self.query_resize_ratio, distortion=cam_query['distortion'], query_camera = raw_query_camera)

        self.dd = None
        self.name_r = None

        self.render_camera = generate_render_camera(self.render_camera_osg).float()
        self.render_config['render_camera'] = self.render_camera_osg

        self.num_init_pose = default_confs['num_init_pose']
        self.padding = default_confs['padding']
        self.gt_init_euler, self.gt_init_translation, self.origin = get_init(self.gt_pose)
        self.euler_angles, self.translation = self._make_noisy_initial_pose(
            self.gt_init_euler,
            self.gt_init_translation,
        )
        self.render_config['init_rot'], self.render_config['init_trans'] = self.euler_angles, self.translation
        default_confs['refine']['origin'] = self.origin
        self.gt_pose_dict = load_poses(self.gt_pose, origin = self.origin)

        self.device = 'cuda'
        self.origin = torch.tensor(self.origin, device=self.device, dtype=torch.float64)
        self.query_camera, self.render_camera = self.query_camera.to(self.device), self.render_camera.to(self.device)

        self.pose_q.put_nowait((self.euler_angles, self.translation))
        self.pose_q.put_nowait((self.euler_angles, self.translation))

    @staticmethod
    def _make_noisy_initial_pose(gt_euler, gt_translation):
        """Make noisy initial pose."""
        pose_noise_m = 2.0
        yaw_noise_deg = 2.0
        noisy_euler = [float(v) for v in gt_euler]
        noisy_euler[2] += yaw_noise_deg
        noisy_ecef = np.asarray(WGS84_to_ECEF(gt_translation), dtype=np.float64)
        noisy_ecef[0] += pose_noise_m
        noisy_ecef[1] += pose_noise_m
        noisy_translation = [float(v) for v in ECEF_to_WGS84(noisy_ecef)]
        return noisy_euler, noisy_translation

    @staticmethod
    def _normalize_pose_name(name):
        """Normalize pose name."""
        base = os.path.basename(name)
        if '_' not in base:
            return base[:-4] + '_0.png'
        return base

    def _compute_frame_error_against_gt(self, qname, pred_translation, pred_euler_angles):
        """Compute frame error against gt."""
        gt_name = self._normalize_pose_name(qname)
        gt_info = self.gt_pose_dict.get(gt_name)
        if gt_info is None:
            return None, None, None, None

        gt_translation = np.asarray(gt_info['trans'], dtype=float)
        gt_euler = np.asarray(gt_info['euler'], dtype=float)
        pred_translation = np.asarray(pred_translation, dtype=float)
        pred_euler_angles = np.asarray(pred_euler_angles, dtype=float)

        gt_eval_euler = [gt_euler[1], gt_euler[0], gt_euler[2]]
        pred_eval_euler = [pred_euler_angles[1], pred_euler_angles[0], pred_euler_angles[2]]
        R_gt, t_gt = euler_angles_to_matrix_ECEF_w2c(gt_eval_euler, gt_translation)
        R_pred, t_pred = euler_angles_to_matrix_ECEF_w2c(pred_eval_euler, pred_translation)

        e_t = float(np.linalg.norm(-t_gt + t_pred, axis=0))
        cos = np.clip((np.trace(np.dot(R_gt.T, R_pred)) - 1) / 2, -1.0, 1.0)
        e_R = float(np.rad2deg(np.abs(np.arccos(cos))))
        return e_t, e_R, gt_euler.tolist(), gt_translation.tolist()

    def _write_reset_report(self, total_frames, reset_count, reset_records):
        """Write reset report."""
        lines = [
            f"total_frames {total_frames}",
            f"reset_threshold_translation_m 20.0",
            f"reset_threshold_rotation_deg 20.0",
            f"reset_count {reset_count}",
        ]
        for record in reset_records:
            lines.append(
                "frame {frame} image {image} error_t_m {error_t_m:.6f} error_r_deg {error_r_deg:.6f}".format(
                    **record
                )
            )
        with open(self.gt_reset_report, "w") as f:
            f.write("\n".join(lines))

    @staticmethod
    def _disable_optimizer_debug_prints(localizer):
        """Disable optimizer debug prints."""
        opts = localizer.refiner.optimizer
        if not isinstance(opts, (list, tuple)):
            opts = [opts]
        for opt in opts:
            cost_fn = getattr(opt, "cost_fn", None)
            if cost_fn is None:
                continue
            if hasattr(cost_fn, "lm_timing_print"):
                cost_fn.lm_timing_print = False
            if hasattr(cost_fn, "angle_debug_print"):
                cost_fn.angle_debug_print = False
            if hasattr(cost_fn, "depth_debug_print"):
                cost_fn.depth_debug_print = False
            if hasattr(cost_fn, "depth_debug_verbose"):
                cost_fn.depth_debug_verbose = False
            if hasattr(cost_fn, "depth_verify_query_print"):
                cost_fn.depth_verify_query_print = False

    # ---------------- CROP ----------------
    def rendering_worker(self):
        """Rendering worker."""
        import torch
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
            torch.manual_seed(self.random_seed)
        from pixloc.crop.ray_casting import TargetLocation
        ref_DOM_path = self.map_config['ref_DOM_path']
        ref_DSM_path = self.map_config['ref_DSM_path']
        ref_npy_path = self.map_config['ref_npy_path']
        if not os.path.exists(ref_DSM_path):
            raise FileNotFoundError(f"NOT FOUND: {ref_DSM_path}")


        ref_rgb_path = self.pre_path
        ref_depth_path = self.pre_path
        paths_pack = (ref_rgb_path, ref_depth_path)

        logging.info(f"Loading Map from {ref_DOM_path}...")
        map_data_pack = read_DSM_config(ref_DSM_path, ref_DOM_path, ref_npy_path)
        _, ray_area, ray_area_minZ, _, _, _ = map_data_pack
        locator = TargetLocation({"ray_casting": {}}, use_dsm=False)
        logging.info("Map Loaded Successfully.")

        fx, fy = np.asarray(self.render_camera.f.cpu(), dtype=np.float64)
        cx, cy = np.asarray(self.render_camera.c.cpu(), dtype=np.float64)
        camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        idx = 0

        while True:
            try:
                item = self.pose_q.get(timeout=1)
            except queue.Empty:
                if self.stop_evt.is_set():
                    break
                continue
            if item is None:
                break
            euler, trans = item  
            euler_pitch, euler_roll, euler_yaw = euler[0], euler[1], euler[2]
            euler_crop = [euler_roll, euler_pitch, euler_yaw]
            pose_data = list(trans) + list(euler_crop)
            name = str(idx)

            try:
                crop_data = process_map_crop(
                    ref_DSM_path,
                    pose_data,
                    ref_npy_path,
                    name,
                    map_data_pack,
                    paths_pack,
                    ray_area,
                    ray_area_minZ,
                    locator=locator,
                    camera_matrix=camera_matrix,
                    camera_size=self.render_camera_osg[:2],
                )
            except Exception as exc:
                logging.error(f"process_map_crop FAILED name={name}: {exc}")
                self.stop_evt.set()
                raise
            color = crop_data['dom_crop']
            points3d = crop_data['point_cloud_crop']
            valid_mask = np.isfinite(points3d).all(axis=-1)    
            if not np.any(valid_mask):
                logging.error(f"NO VALID POINTS: frame={name}")
                continue


            target_w, target_h = int(self.render_camera_osg[0]), int(self.render_camera_osg[1])
            color = cv2.resize(color, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            points3d = cv2.resize(points3d.astype(np.float64), (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            mask = valid_mask.astype(np.uint8)
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            if self.padding:
                pad_h = (16 - target_h % 16) % 16
                pad_w = (16 - target_w % 16) % 16
                if pad_h or pad_w:
                    color = cv2.copyMakeBorder(color, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
                    mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
                    points3d = cv2.copyMakeBorder(points3d, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            mask = mask.astype(bool) & np.isfinite(points3d).all(axis=-1)


            points_valid = points3d[mask]
            if points_valid.shape[0] == 0:
                logging.error(f"NO VALID POINTS AFTER PADDING: frame={name}")
                continue
            sample_num = min(500, points_valid.shape[0])
            sel = np.random.choice(points_valid.shape[0], sample_num, replace=False)
            points_sampled = points_valid[sel]
            coords_all = np.argwhere(mask)  # (N,2) -> row, col on padded image
            coords_sampled = coords_all[sel]

            p2d_r_np = np.stack([coords_sampled[:, 1], coords_sampled[:, 0]], axis=1).astype(np.float32)

            visible_r_np = np.ones((sample_num,), dtype=bool)


            p2d_r = torch.from_numpy(p2d_r_np).view(1, 1, -1, 2)
            visible_r = torch.from_numpy(visible_r_np).view(1, 1, -1)

            try:
                while True:
                    try:
                        self.task_q.put(
                            (color, points_sampled, p2d_r, visible_r, euler, trans),
                            timeout=1,
                        )
                        break
                    except queue.Full:
                        if self.stop_evt.is_set():
                            break
                        continue
            except Exception as exc:
                logging.error(f"task_q put FAILED frame={name}: {exc}")
                break
            idx += 1

        self.stop_evt.set()
        while True:
            try:
                self.task_q.put(None, timeout=1)
                break
            except queue.Full:
                continue
        self.task_q.close(); self.task_q.join_thread()
        self.pose_q.close(); self.pose_q.join_thread()

    # ---------------- LOCALIZATION ----------------
    def localization_worker(self):
        """Localization worker."""
        # Small CPU geometry batches and 6x6 solves avoid thread-pool scheduling overhead.
        torch.set_num_threads(1)
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
            torch.manual_seed(self.random_seed)
        from pixloc.localization import RenderLocalizer
        localizer = RenderLocalizer(self.conf)
        self._disable_optimizer_debug_prints(localizer)
        results = []  
        flag = True
        last_euler, last_trans = None, None
        reset_count = 0
        reset_records = []
        depth_txt_path = self.depth_txt_path
        angle_txt_path = self.angle_txt_path
        gt_depth_list = []
        if os.path.exists(depth_txt_path):
            with open(depth_txt_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        try:
                            gt_depth_list.append(float(parts[1]))
                        except ValueError:
                            logging.warning(f"NO DEPTH FOUND: {line.strip()}")
            logging.info(f"FROM {depth_txt_path} READ {len(gt_depth_list)} DEPTH DATA")
        else:
            logging.error(f"DEPTH FILE NOT FOUND: {depth_txt_path}")

        gt_roll_list = []
        gt_pitch_list = []
        if os.path.exists(angle_txt_path):
            with open(angle_txt_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            gt_roll_list.append(float(parts[1]))
                            gt_pitch_list.append(float(parts[2]))
                        except ValueError:
                            logging.warning(f"NO ANGLE VALUES FOUND: {line.strip()}")
            logging.info(f"FROM {angle_txt_path} READ {len(gt_roll_list)} ANGLE DATA")
        else:
            logging.warning(f"ANGLE FILE NOT FOUND: {angle_txt_path}")

        warned_missing_depth = False
        warned_missing_angle = False
        for idx, (img_path, img_tensor) in enumerate(zip(self.img_list, self.query_list)):

            while True:
                try:
                    item = self.task_q.get(timeout=1)
                    break
                except queue.Empty:
                    if self.stop_evt.is_set():
                        return
                    continue
            if item is None:       
                break
            color, depth, p2d_r, visible_r, render_euler, render_trans = item

            if last_trans is None:
                last_euler, last_trans = render_euler, render_trans
            P3d, T_w2c_mod, T_init, dd, p2d_r_final, render_T_ecef = self.back_project(depth, p2d_r, render_euler, render_trans, last_euler, last_trans)

            ref_DSM_path = self.map_config["ref_DSM_path"]
            if idx < len(gt_depth_list):
                gt_depth = gt_depth_list[idx]
                # print(f"idx: {idx} ; gt_depth: {gt_depth}")
            else:
                gt_depth = None
                if not warned_missing_depth:
                    logging.warning(f"DEPTH COUNT({len(gt_depth_list)}) IS LESS THAN IMAGE COUNT({len(self.img_list)}), SUBSEQUENT FRAMES WILL NOT USE DEPTH")
                    warned_missing_depth = True


            if idx < len(gt_roll_list) and idx < len(gt_pitch_list):
                gt_roll = gt_roll_list[idx]
                gt_pitch = gt_pitch_list[idx]

            else:
                gt_roll = None
                gt_pitch = None
                if not warned_missing_angle:
                    logging.warning(f"ANGLE COUNT({len(gt_roll_list)}) IS LESS THAN IMAGE COUNT({len(self.img_list)}), SUBSEQUENT FRAMES WILL NOT USE ANGLE")
                    warned_missing_angle = True
            current_n = p2d_r_final.shape[-2] 
            visible_r_final = torch.ones((1, current_n), dtype=torch.bool, device=self.device)
            ret = localizer.run_query(
                img_path, self.query_camera, self.render_camera,
                color,  # render_frame
                query_T = T_init,
                render_T= T_w2c_mod,
                Points_3D_ECEF = P3d,
                query_resize_ratio = self.query_resize_ratio,
                p2d_r=p2d_r_final,
                visible_r=visible_r_final,
                dd = dd,
                gt_depth=gt_depth,
                gt_roll=gt_roll,
                gt_pitch=gt_pitch,
                dsm_path=ref_DSM_path,
                render_T_ecef=render_T_ecef,  
                gt_pose_dict=self.gt_pose_dict,
                last_frame_info = self.last_frame_info,
                image_query = img_tensor
            )
            pred_euler = ret['euler_angles']
            pred_trans = ret['translation']
            err_t, err_r, gt_euler, gt_trans = self._compute_frame_error_against_gt(
                img_path,
                pred_trans,
                pred_euler,
            )
            use_gt_reset = (
                err_t is not None
                and err_r is not None
                and (err_t > 20.0 or err_r > 20.0)
            )
            if use_gt_reset:
                reset_count += 1
                reset_records.append({
                    "frame": idx,
                    "image": os.path.basename(img_path),
                    "error_t_m": err_t,
                    "error_r_deg": err_r,
                })
                next_euler = gt_euler
                next_trans = gt_trans
                self.last_frame_info['observations'] = []
                self.last_frame_info.pop('euler_angles', None)
                self.last_frame_info.pop('translation', None)
            else:
                next_euler = pred_euler
                next_trans = pred_trans

            last_euler, last_trans = next_euler, next_trans

            if idx < len(self.img_list)-1:
                while True:
                    try:
                        self.pose_q.put((next_euler, next_trans), timeout=1)
                        break
                    except queue.Full:
                        if self.stop_evt.is_set():
                            break
                        continue

            qname = os.path.basename(img_path)
            results.append(f"{qname} {' '.join(map(str, pred_trans))} "
                           f"{' '.join(map(str, [pred_euler[1], pred_euler[0], pred_euler[2]]))}")

            if self.stop_evt.is_set():
                break
        with open(self.estimated_pose, "w") as f:
            f.write("\n".join(results))
        self._write_reset_report(len(results), reset_count, reset_records)
        while True:
            try:
                self.pose_q.put(None, timeout=1)
                break
            except queue.Full:
                continue
        self.stop_evt.set()
        self.task_q.close(); self.task_q.join_thread()
        self.pose_q.close(); self.pose_q.join_thread()
        logging.info('Localization process done')

    def back_project(self, points_3d_input, p2d_r_input, euler_angles, translation, query_euler_angles, query_translation, num_samples = None, device = 'cuda'):
        # Prepare native map coordinates on the CPU used by pyproj.
        if not torch.is_tensor(points_3d_input):
            points_3d = torch.as_tensor(points_3d_input, device='cpu', dtype=torch.float64)
        else:
            points_3d = points_3d_input.cpu()
        if p2d_r_input is not None:
            if not torch.is_tensor(p2d_r_input):
                 p2d_r_input = torch.as_tensor(p2d_r_input, device='cpu')
            else:
                 p2d_r_input = p2d_r_input.cpu()
        T_render_in_ECEF_c2w = torch.as_tensor(
            euler_angles_to_matrix_ECEF(euler_angles, translation),
            device='cpu', dtype=torch.float64
        )
        Points_3D_ECEF, T_render_in_ECEF_w2c_modified, T_initial_pose_candidates, dd, p2d_r_filtered, render_T_ecef = get_3D_samples_v3(
            mkpts_r=p2d_r_input,
            depth_mat=points_3d,
            T_c2w=T_render_in_ECEF_c2w,
            camera=self.render_camera,
            euler_angles=euler_angles,
            translation=translation,
            query_euler_angles=query_euler_angles,
            query_translation=query_translation,
            origin=self.origin,
            num_init_pose=self.num_init_pose,
            mul=self.mul,
            map_crs=self.map_crs,
            device=device,
        )
        return Points_3D_ECEF, T_render_in_ECEF_w2c_modified, T_initial_pose_candidates, dd, p2d_r_filtered, render_T_ecef

    def eval(self):
        """Eval."""
        evaluate(self.estimated_pose, self.gt_pose)
    def run(self):
        """Run."""
        ctx = mp.get_context("spawn")       
        p_render = ctx.Process(target=self.rendering_worker, daemon=True)
        p_loc    = ctx.Process(target=self.localization_worker, daemon=True)

        p_render.start(); p_loc.start()
        p_loc.join()                      
        p_render.join(5)                   
        if p_render.is_alive():             
            p_render.terminate()
            p_render.join()
def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(description="Task")

    parser.add_argument(
        "-c", "--config",
        type=str,
        default="configs/feicuiwan_m4t.yaml",
        help="Path to the configuration file (YAML format)"
    )

    parser.add_argument(
        "--name",
        type=str,
        default="0018_V",
        help="Experiment name, used for logging"
    )

    parser.add_argument(
        "--init_euler",
        type=str,
        default="[0.0, 37.1, -42.4]",
        help="Initial Euler angles (format: [roll, pitch, yaw])"
    )

    parser.add_argument(
        "--init_trans",
        type=str,
        default="[112.999054, 28.290497, 157.509]",
        help="Initial translation (format: [x, y, z])"
    )

    args = parser.parse_args()

    return args

if __name__ == "__main__":
    args = parse_args()
    init_euler = args.init_euler
    init_trans = args.init_trans
    name = args.name
    config_file = args.config

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    render_config = config["render_config"]
    default_confs = config["default_confs"]
    default_paths = config["default_paths"]
    dual_task = DualProcessTask(config,  name=name)
    dual_task.run()
    dual_task.eval()
