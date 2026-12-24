import logging
from scipy.spatial.transform import Rotation as R

from pixloc.utils.transform import WGS84_to_ECEF, get_rotation_enu_in_ecef
import numpy as np
logger = logging.getLogger(__name__)

def euler_angles_to_matrix_ECEF_w2c(euler_angles, trans):
    lon, lat, _ = trans
    rot_pose_in_enu = R.from_euler('xyz', euler_angles, degrees=True).as_matrix()  # ZXY 东北天
    rot_enu_in_ecef = get_rotation_enu_in_ecef(lon, lat)
    R_c2w = np.matmul(rot_enu_in_ecef, rot_pose_in_enu)
    t_c2w = WGS84_to_ECEF(trans)

    return R_c2w, np.array(t_c2w)
def evaluate(results, gt, only_localized=False):
    """
    Evaluate the accuracy of pose predictions by comparing them with ground truth poses.

    Args:
        results (str): Path to the file containing the predicted poses.
        gt (str): Path to the file containing the ground truth poses.
        only_localized (bool): Flag to skip unlocalized images. Defaults to False.

    Returns:
        str: A formatted string with the evaluation results.
    """
    predictions = {}
    test_names = []
    with open(results, 'r') as f:
        for data in f.read().rstrip().split('\n'):
            tokens = data.split()
            name = tokens[0].split('/')[-1]
            t, e = np.split(np.array(tokens[1:], dtype=float), [3])
            e = [e[1], e[0], e[2]]
            R_c2w, t_c2w = euler_angles_to_matrix_ECEF_w2c(e, t)

            predictions[name] = (R_c2w, t_c2w, e)
            test_names.append(name)

    gts = {}
    with open(gt, 'r') as f:
        for data in f.read().rstrip().split('\n'):
            tokens = data.split()
            name = tokens[0].split('/')[-1]  #'0_0.png, 0.jpg
            if '_' not in name:
                name = name[:-4] +'_0.png'

            t, e = np.split(np.array(tokens[1:], dtype=float), [3])
            e = [e[1], e[0], e[2]]
            R_c2w, t_c2w = euler_angles_to_matrix_ECEF_w2c(e, t)

            gts[name] = (R_c2w, t_c2w, e)
    errors_t = []
    errors_R = []
    errors_yaw = []
    e_trans_list = []
    for name in test_names:
        if name not in predictions:
            if only_localized:
                continue
            e_t = np.inf
            e_R = 180.
        else:

            R_gt, t_gt, euler_gt = gts[name.split('_')[0]+'_0.png']
            R, t, euler = predictions[name]

            e_t = np.linalg.norm(-t_gt + t, axis=0)
            cos = np.clip((np.trace(np.dot(R_gt.T, R)) - 1) / 2, -1., 1.)
            e_R = np.rad2deg(np.abs(np.arccos(cos)))
            delta = (euler[-1] - euler_gt[-1] + 180) % 360 - 180
            e_yaw = abs(delta)


        errors_t.append(e_t)
        errors_R.append(e_R)
        errors_yaw.append(e_yaw)
    errors_t = np.array(errors_t)
    errors_R = np.array(errors_R)
    errors_yaw = np.array(errors_yaw)

    med_t = np.median(errors_t)
    std_t = np.std(errors_t)
    med_R = np.median(errors_R)
    std_R = np.std(errors_R)
    med_yaw = np.median(errors_yaw)
    std_yaw = np.std(errors_yaw)

    out = '\nMedian errors: {:.3f}m, {:.3f}deg, {:.3f}deg\n'.format(med_t, med_R, med_yaw)
    out += 'Std errors: {:.3f}m, {:.3f}deg, {:.3f}deg\n'.format(std_t, std_R, std_yaw)

    out += 'Percentage of test images localized within:'

    threshs_t = [1, 3, 5, 10]
    threshs_R = [1.0, 3.0, 5.0, 10.0]
    threshs_yaw = [0.01, 0.02, 0.05, 0.1, 0.2]
    for th_t, th_R in zip(threshs_t, threshs_R):
        ratio = np.mean((errors_t < th_t) & (errors_R < th_R))
        out += '\n\t{:.0f}cm, {:.1f}deg : {:.2f}%'.format(th_t * 100, th_R, ratio * 100)


    print(out)
    return out
