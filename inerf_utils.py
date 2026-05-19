import torch
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
from scipy.linalg import norm as norm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FY_EPSILON = 1.0e-6
COS_THRESH = (1.0 - FY_EPSILON)

# Should be able to replace this with the neural feature detector we tested later

def find_POI(img_rgb, render=False): # img - RGB image in range 0...255
    img = np.copy(img_rgb)
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    sift = cv2.SIFT_create()
    keypoints = sift.detect(img, None)

    # Initiate ORB detector
    # orb = cv2.ORB_create()
    # find the keypoints with ORB
    # keypoints2 = orb.detect(img_gray,None)

    if render:
        feat_img = cv2.drawKeypoints(img_gray, keypoints, img)
    else:
        feat_img = None


    xy = [keypoint.pt for keypoint in keypoints]
    xy = np.array(xy).astype(int)

    # Remove duplicate points
    xy_set = set(tuple(point) for point in xy)
    xy = np.array([list(point) for point in xy_set]).astype(int)

    extras = {
    'features': feat_img
    }

    return xy, extras # pixel coordinates


def calcSO3Err(R_gt, R_est):
    ''' angle between two rotation matrices (in degrees) '''
    r_gt = R.from_matrix(R_gt)
    r_est = R.from_matrix(R_est)

    delta = r_est*(r_gt.inv())

    # get in axis-angle form
    delta_theta = delta.as_rotvec(degrees=True)

    return norm(delta_theta)

    #rotDiff = np.dot(R_gt, np.transpose(R_est))
    #trace = np.trace(rotDiff) 
    #if trace < -1 and (-1 - trace) < 0.0001:
    #    return np.rad2deg(np.arccos(-1))
    #if trace > 3 and (trace - 3) < 0.0001:
    #    return np.rad2deg(np.arccos(1))
    #return np.rad2deg(np.arccos((trace-1.0)/2.0))

def calcSE3Err(T_gt, T_est):
    ''' translation err & angle between two rotation matrices (in degrees) '''
    ang_err_deg = calcSO3Err(T_gt[0:3, 0:3], T_est[0:3, 0:3])
    t_err = np.linalg.norm(T_gt[0:3, 3] - T_est[0:3, 3])
    return t_err, ang_err_deg

def skew_matrix_torch(vector):  # vector to skewsym. matrix

    ss_matrix = torch.zeros((3,3))
    ss_matrix[0, 1] = -vector[2]
    ss_matrix[0, 2] = vector[1]
    ss_matrix[1, 0] = vector[2]
    ss_matrix[1, 2] = -vector[0]
    ss_matrix[2, 0] = -vector[1]
    ss_matrix[2, 1] = vector[0]

    return ss_matrix

def rot_matrix_to_vec(R):
    batch_dims = R.shape[:-2]

    trace = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1)

    def acos_safe(x, eps=1e-7):
        """https://github.com/pytorch/pytorch/issues/8069"""
        slope = np.arccos(1-eps) / eps
        # TODO: stop doing this allocation once sparse gradients with NaNs (like in
        # th.where) are handled differently.
        buf = torch.empty_like(x)
        good = abs(x) <= 1-eps
        bad = ~good
        sign = torch.sign(x[bad])
        buf[good] = torch.acos(x[good])
        buf[bad] = torch.acos(sign * (1 - eps)) - slope*sign*(abs(x[bad]) - 1 + eps)
        return buf

    # angle = torch.acos((trace - 1) / 2)[..., None]
    angle = acos_safe((trace - 1) / 2)[..., None]
    # print(trace, angle)

    vec = (
        1
        / (2 * torch.sin(angle + 1e-10))
        * torch.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            dim=-1,
        )
    )

    # needed to overwrite nanes from dividing by zero
    vec[angle[..., 0] == 0] = torch.zeros(3, device=R.device)

    # eg TensorType["batch_size", "views", "max_objects", 3, 1]
    rot_vec = (angle * vec)[...]

    return rot_vec

def vec_to_rot_matrix(rot_vec):
    assert not torch.any(torch.isnan(rot_vec))

    angle = torch.norm(rot_vec, dim=-1, keepdim=True)

    axis = rot_vec / (1e-10 + angle)
    S = skew_matrix(axis)
    # print(S.shape)
    # print(angle.shape)
    angle = angle[...,None]
    rot_matrix = (
            torch.eye(3, device=device)
            + torch.sin(angle) * S
            + (1 - torch.cos(angle)) * S @ S
            )
    return rot_matrix

def skew_matrix(vec):
    batch_dims = vec.shape[:-1]
    S = torch.zeros(*batch_dims, 3, 3, device=device)
    S[..., 0, 1] = -vec[..., 2]
    S[..., 0, 2] =  vec[..., 1]
    S[..., 1, 0] =  vec[..., 2]
    S[..., 1, 2] = -vec[..., 0]
    S[..., 2, 0] = -vec[..., 1]
    S[..., 2, 1] =  vec[..., 0]
    return S