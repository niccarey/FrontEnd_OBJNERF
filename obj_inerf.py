#%%
import cv2
import torch
import time
import matplotlib.pyplot as plt
import numpy as np
import torch.optim as optim
import open3d as o3d

from pathlib import Path
from collections import defaultdict

from torchmetrics.regression import MeanAbsolutePercentageError

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils import colormaps
from inerf_utils import *
from typing import List

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# to improve robustness: 
# (1) change camera pose representation
# (2) implement the Adam optimizer (with first and second moments) independently on both subspaces
# (3) start the optimization from multiple points simultaneously (but have a staged 
# filter to quickly reduce to a manageable sampling space)
# (4) update loss function to MAPE or sMAPE
# (5) create a more appropriate class /method structure for the stuff currently wanged into util file

# start off using a known and functional (non-object-based) NERF to implement parellelization
# then try to change the representation and optimizer operation
# now try and do this on an object-based nerf (preferably a non synthetic one)


def def_value():
    return "Not Present"

# %%
class NeRF():
    def __init__(self, config_path: Path, res_factor=None) -> None:
        self.config_path = config_path
        self.res_factor = res_factor

        self.init_pipeline()
        self.get_cameras()

    def init_pipeline(self):
        # Prepare model
        _, self.pipeline, _, _ = eval_setup(
            self.config_path, 
            test_mode="inference",
        )

    def get_cameras(self):
        # Camera object contains camera intrinsic and extrinsics
        self.cameras = self.pipeline.datamanager.train_dataparser_outputs.cameras

        # Scales the camera intrinsics
        if self.res_factor is not None:
            self.cameras.rescale_output_resolution(self.res_factor)

    def get_poses(self):
        # poses are 3x4
        return self.cameras.camera_to_worlds

    def get_camera_intrinsics(self):
        # Gets camera intrinsic K matrix
        K = self.cameras[0].get_intrinsics_matrices()
        return int(2*K[1, 2]), int(2*K[0, 2]), K

    # to-do: more elegant training/testing flag, using batch is a bit obscure.

    def render(self, pose, batch=None):
        # Render from a single pose 
        camera_to_world = pose[None,:3, ...]

        # Creates camera object
        cameras = Cameras(
            camera_to_worlds=camera_to_world,
            fx=self.cameras[0].fx,
            fy=self.cameras[0].fy,
            cx=self.cameras[0].cx,
            cy=self.cameras[0].cy,
            camera_type=CameraType.PERSPECTIVE,
        )

        cameras = cameras.to(device)

        aabb_box = None #self.pipeline.model.scene_box.aabb
        tnow = time.time()

        if batch is None: # render
            with torch.no_grad():
                camera_ray_bundle = cameras.generate_rays(camera_indices=0, aabb_box=aabb_box)
                outputs = self.pipeline.model.get_outputs_for_camera_ray_bundle(camera_ray_bundle)

        else: # we are training
            camera_ray_bundle = cameras.generate_rays(camera_indices=0, aabb_box=aabb_box, coords=torch.tensor(batch))
            outputs = self.pipeline.model(camera_ray_bundle)    
     
        # print('Rendering time: ', time.time() - tnow)

        return outputs


#config_path = Path("./outputs/poster/nerfacto/2023-08-16_112123/config.yml")

config_path = Path (".outputs/nerf_test/nerfacto/2023-08-21_153302/config.yml")

res_factor = 0.3
nerf = NeRF(config_path, res_factor=res_factor)
poses = nerf.get_poses()
H, W, K = nerf.get_camera_intrinsics()

# %%

## Here we perform iNeRF gradient descent. 
# Lets first define some parameters

inerf_params = {
    'dil_iter': 3,      # Dilation per iteration
    'kernel_size': 5,   # Kernel size to dilate
    'lr': 0.01,         # Learning rate
    'batch_size': 512,  # Number of rays to sample
    'error_print_rate': 20, # Print errors every X iterations
    'render_rate': 100, # Render estimate at ever X iterations
    'render_viz': True  # Whether to render estimate
}

# %%
# Our estimator helper functions
def measurement_fn(pose, target, batch):

    # Batch is (x, y) pixel coordinates corresponding to rays we want to sample (N x 2).
    # Coords should be (y, x)
    batch = torch.from_numpy(batch)
    coords = torch.zeros_like(batch)
    coords[:, 0] = batch[:, 1]
    coords[:, 1] = batch[:, 0]

    # Renders the subset image. Output also contains a depth channel for use with depth data if one chooses
    outputs = nerf.render(pose[:3], coords)
    output_rgb = outputs["rgb"]
    output_dp = outputs["depth"]

    # now need to filter the rgb output using the depth map. What are the depth parameters?
    output = output_rgb

    # Subset sample from target image
    target = target[batch[:, 1], batch[:, 0]]

    # Computes MSE
    # loss_rgb = torch.mean((output-target)**2)

    # update: using MAPE (slightly more robust, but I think we are still going to suffer badly from noise)
    MAPE = MeanAbsolutePercentageError().to(device)
    loss_rgb = MAPE(output, target)

    return loss_rgb


def extract_sampling_coords(sensor_image, mask_array = None, show_kp=False, dil_iter=3, kernel_size=5,):

    obs_img_noised = sensor_image

    if mask_array is not None:
        # mask array is TRUE where we want to eliminate data
        obs_img_noised[mask_array>0] = 0

    H_obs, W_obs = sensor_image.shape[0:2]

    # find points of interest of the observed image
    POI, extras = find_POI(obs_img_noised, render=show_kp)  # xy pixel coordinates of points of interest (N x 2)
    print(f'Found {POI.shape[0]} features')

    ### IF FEATURE DETECTION CANT FIND POINTS, RETURN INITIAL
    if len(POI.shape) == 1:
        error_text = 'Feature Detection Failed.'
        print(f'{error_text:.^20}')
        return init_pose.clone().detach(), False

    # Turn image from 0-255 to 0-1
    obs_img_noised = (np.array(obs_img_noised) / 255.).astype(np.float32)
    obs_img_noised = torch.tensor(obs_img_noised).cuda()

    # create coordinate grid (H, W, 2), (x, y)
    coords = np.asarray(np.stack(np.meshgrid(np.linspace(0, W_obs - 1, W_obs), np.linspace(0, H_obs - 1, H_obs)), -1), dtype=int)

    # create sampling mask for interest region sampling strategy
    interest_regions = np.zeros((H_obs, W_obs, ), dtype=np.uint8)

    # Interest regions is a mask. 1 if we want to propose sampling there. POI are pixel coordinates (x, y)
    # Too large to use the whole region. We need to sample only from masked image, in the first place
    interest_regions[POI[:,1], POI[:,0]] = 1
  
    # Dilate the interest features to expand the sampling region
    I = dil_iter
    interest_regions = cv2.dilate(interest_regions, np.ones((kernel_size, kernel_size), np.uint8), iterations=I)
    interest_regions = np.array(interest_regions, dtype=bool)


    # Turn the interest regions mask into a set of (x, y) coordinates (N, 2)
    interest_regions = coords[interest_regions]

    return interest_regions, obs_img_noised


def estimate_relative_pose(obs_img_noised, interest_regions, init_pose, k_fin = 300, mask_array=None, obs_img_pose=None, show_kp=False,
dil_iter=3, kernel_size=5, lr=0.01, batch_size=512, error_print_rate=20, render_rate=100, render_viz=True):

        #Pose to be optimized is 6-dimensional (vector, translation). Add small epsilon to avoid singularities

        # Change init_pose to be a full transform. Now split to use a double optimization scheme (check loss rates)

        optimized_state = init_pose.clone().detach() + 1e-6
        #optimized_state.requires_grad_(True)

        optimized_rot =  vec_to_rot_matrix(optimized_state[:3]) #init_pose[:3,:3].clone().detach() + 1e-6
        optimized_trans = optimized_state[3:] #init_pose[:3,3].clone().detach() + 1e-6
        optimized_rot.requires_grad_(True)
        optimized_trans.requires_grad_(True)

        print('Initial state: ', optimized_rot)
        print('Initial state: ', optimized_trans)

        # Create optimizer
        #optimizer = torch.optim.Adam(params=[optimized_state], lr=lr, betas=(0.9, 0.999))

        # rotation matrix appears to become ill-conditioned. Switching between axis-angle and rotation matrix does work to recondition
        # so we could re-implement that, or use the 4-param pose representation that is supposed to be more robust.

        # two-set optimizer:
        optimizer = torch.optim.Adam([{'params': [optimized_rot]}, {'params':[optimized_trans], 'lr':1e-3}], lr = lr, betas=(0.9,0.999))

        for k in range(k_fin):
            optimizer.zero_grad()

            # Randomly choose a batch of rays from the interest regions of size batch_size
            rand_inds = np.random.choice(interest_regions.shape[0], size=batch_size, replace=False)
            batch = interest_regions[rand_inds]

            optimized_pose = torch.eye(4, device=device)

            # the original inerf implementation eliminated this issue by axis-angle representation
            # we can try using svd, but this will not back propagate properly. Can use axis-angle, but the NVidia implementation
            # explicitly calls out SO3 as being preferable. Do they say how they maintained conditioning?

            # recondition matrix in case of errors:

            optimized_pose[:3, :3] = optimized_rot ##vec_to_rot_matrix(optimized_state[:3])
            optimized_pose[:3, -1] = optimized_trans #optimized_state[3:]

            # Generate loss by rendering NeRF and taking MSELoss to incoming image
            loss = measurement_fn(optimized_pose, obs_img_noised, batch)

            loss.backward()
            optimizer.step()

            # NOT IMPLEMENTED: EXPONENTIAL DECAY OF LEARNING RATE (why ddid we have such a fast rate drop off?)
            # try linear rate adjustment

            # new_lrate = self.lrate * (0.8 ** ((k + 1) / 100))
            # new_lrate = extra_arg_dict['lrate'] * np.exp(-(k)/1000)

            #for param_group in optimizer.param_groups:
            #    param_group['lr'] = new_lrate

            # print results periodically
            if obs_img_pose is not None and ((k + 1) % error_print_rate == 0 or k == 0):
                print('Step: ', k)
                print('Loss: ', loss)
                print('State: ', optimized_rot, optimized_trans)

                with torch.no_grad():
                    # Calculates the pose error between estimate and ground-truth
                    # let's leave this for now (it shouldn't impact the actual solve)
                    pose = torch.eye(4, device = device)
                    pose[:3, :3] = optimized_rot # vec_to_rot_matrix(optimized_state[:3])
                    pose[:3, 3] = optimized_trans  #optimized_state[3:]
                    pose_error = calcSE3Err(pose.detach().cpu().numpy(), obs_img_pose.cpu().numpy())
                    print('error', pose_error)
                    print('-----------------------------------')
                    
                    if (k+1) % render_rate == 0 and render_viz:
                        # Render the estimate vs. ground-truth
                        rgb = nerf.render(pose)['rgb']
                        rgb = torch.squeeze(rgb).cpu().detach().numpy()
                        
                        #Add keypoint visualization
                        render = rgb.reshape((obs_img_noised.shape[0], obs_img_noised.shape[1], -1))
                        gt_img = obs_img_noised.cpu().numpy()
                        render[batch[:, 1], batch[:, 0]] = np.array([0., 1., 0.])
                        gt_img[batch[:, 1], batch[:, 0]] = np.array([0., 1., 0.])

                        fig, axarr = plt.subplots(2)
                        fig.suptitle(f'Grad step: {k+1}. Trans. error: {pose_error[0]} m. Rotate. error: {pose_error[1]} deg.')
                        axarr[0].imshow(gt_img)
                        axarr[0].set_title('Ground Truth')

                        axarr[1].imshow(render)
                        axarr[1].set_title('NeRF Render')

                        plt.pause(1)

        print("Done with main relative_pose_estimation loop")
        # return a damn matrix
        optimized_state = torch.zeros(6, device = device)
        optimized_state[:3] = rot_matrix_to_vec(optimized_rot)
        optimized_state[3:] = optimized_trans

        return optimized_state.clone().detach(), loss, True

#%%

# -----------------------
# TEST CODE - todo, collect into a function

res_factor = 0.3
nerf = NeRF(config_path, res_factor=res_factor)
poses = nerf.get_poses()
H, W, K = nerf.get_camera_intrinsics()
# %%

# Performing iNeRF
# Choose a desired image and pose from test set
index = 60
pose_gt = poses[index].to(device)

img_gt = (nerf.render(pose_gt)['rgb']).cpu().numpy()
img_gt = (img_gt*255).astype(np.uint8)

# apply depth filter for comparison


#mask_gt = cv2.imread("/home/nicc/Documents/NERFdata/data/nerfstudio/hanger/mask/mask_frame_" + str(index)+".png")
# need to scale according to res_factor:
#resampled_mask = cv2.resize(mask_gt, [int(res_factor*mask_gt.shape[1]), int(res_factor*mask_gt.shape[0])], interpolation = cv2.INTER_AREA)
#bw_mask_array = (resampled_mask < 125)

# Seem to have lost autograd somewhere - change everything to be SE3? Or input/output should be SO3 + T3

# PARALLELISATION:

# Generate a set of PN camera pose hypotheses.
# Run a relative pose estimation for s1 = not that many steps.
# Measure losses and rank. Keep 0 < r < 1 of the hypotheses with the lowest losses.
# Resample a new starting set of hypotheses around these retained values.
# Iterate for S steps, reducing r each round.

# values from parallel paper: 
# S = 4 (4x randomisation and resampling)
# s1 = s2 = s3 ... = 512
# PN = 64
# r = 0.25, reduced by half every sampling round 
# lr_translation = 0.003, lr_rotation = 0.005
# can decay learning rates if desired.

# Randomised pose perturbation
# todo: assuming we're mostly looking at the object in question, could randomize using a fibonacci sphere sample
# around a workcell origin or centre point

# we should parallelize this, obviously, but to debug we'll do it in sequence for now
pN = 64

# First, generate the starting pose stack
# pose_gt is 3x4 for some reason?

# instead of an initial perturbation, 
# Choose a random sampling from the pose set:
hypoth_index = torch.randint(1,len(poses),(pN,)).to(device)
hypoth_list = []

#init_pose =  torch.zeros(6, device=device)
#init_pose[:3] = rot_matrix_to_vec(pose_gt[:3, :3])+ 0.02*torch.randn(3, device=device)
#init_pose[3:] = pose_gt[:3, -1]+ 0.05*torch.randn(3, device=device)

#hypoth_list.append(init_pose)

# looking at a range of +/- 20 degrees at most here
# to-do: once we have it working within this window, see how we go with randomly sampling from the transform json file

#for hypoth_start in range(pN):
#    next_pose = torch.zeros(6, device=device)
#    next_pose[:3] = init_pose[:3] + 0.1 * torch.randn(3, device=device) # rot_matrix_to_vec(pose_gt[:3, :3])+ 0.02*torch.randn(3, device=device)
#    next_pose[3:] = init_pose[3:] + 0.15*torch.randn(3, device=device)

    #next_pose[:3] = #rot_matrix_to_vec(pose_gt[:3, :3])+ 0.1*torch.randn(3, device=device)
    #next_pose[3:] = #pose_gt[:3, -1]+ 0.15*torch.randn(3, device=device)

#    hypoth_list.append(next_pose)

for i in hypoth_index:
    load_pose = poses[i].to(device)
    next_pose = torch.zeros(6, device=device)
    next_pose[:3] = rot_matrix_to_vec(load_pose[:3, :3]) + 0.005*torch.randn(3, device=device)
    next_pose[3:] = load_pose[:3,-1] + 0.01*torch.randn(3, device=device)

    hypoth_list.append(next_pose)

hypoth_pose = torch.stack(hypoth_list, dim=0)

S1_params = {
    'dil_iter': 3,      # Dilation per iteration
    'kernel_size': 5,   # Kernel size to dilate
    'lr': 0.005,         # Learning rate
    'batch_size': 256,  # Number of rays to sample
    'error_print_rate': 20, # Print errors every X iterations
    'render_rate': 100, # Render estimate at ever X iterations
    'render_viz': False  # Whether to render estimate
}

s_list = []

# quick way to improve speed: we only need to run the feature detector once. 
roi, obs_img = extract_sampling_coords(img_gt, dil_iter = S1_params['dil_iter'], kernel_size=S1_params['kernel_size'])

# need to run this as a Torchscript module to get parallelisation
futures : List[torch.jit.Future[torch.Tensor]] = []

for init_loop in range(64):
    futures.append(torch.jit.fork(estimate_relative_pose,obs_img,  roi, hypoth_pose[init_loop,...], k_fin=512, **S1_params))

results = []
for future in futures:
    results.append(torch.jit.wait(future))
#    updated_hypoth, hypoth_loss, fin = estimate_relative_pose(img_gt, hypoth_pose[init_loop,...], obs_img_pose=pose_gt, k_fin = 512, **S1_params)
#    s_list.append([updated_hypoth, hypoth_loss]) # append tuple

s_list = results
s_list.sort(key=lambda a:a[1])

r = 0.25


# try to iterate here
for s_step in range(5):
    print("Next layer starting...")
    pN_s = int(r*pN)
    s_short = s_list[:pN_s]
    if len(s_short) < 2: 
        # our target start point should be all that's left
        break 
    
    s_hypoth = []
    s_hypoth = [s_output[0].to(device) for s_output in s_short] # this is now a list of 4x4 transforms, ideally

    # now, randomly sample around each of these best values
    # we now keep the sampling relatively tight, since hopefully we're narrowing in on a decent value
    s_reinit = []
    for s_pose in s_hypoth:
        s_reinit.append(s_pose)
        for i in range(2):
            s_new =  torch.zeros(6, device=device)
            s_new[:3] = s_pose[:3] + 0.02*torch.rand(3, device = device)#s_pose[:3] + 0.02*torch.randn(3, device=device)
            s_new[3:] = s_pose[3:] + 0.05*torch.randn(3, device=device) #s_pose[3:]+ 0.05*torch.randn(3, device=device)
            s_reinit.append(s_new)

    s_list = []

    futures : List[torch.jit.Future[torch.Tensor]] = []

    for s_loop in range(len(s_reinit)):
        futures.append(torch.jit.fork(estimate_relative_pose,obs_img,  roi, s_reinit[s_loop], k_fin=512, **S1_params))

    results = []
    for future in futures:
        results.append(torch.jit.wait(future))

        #updated_hypoth, hypoth_loss, fin = estimate_relative_pose(img_gt, s_reinit[s_loop], k_fin = 512, **S1_params)
        #s_list.append([updated_hypoth, hypoth_loss]) # append tuple

    s_list = results
    s_list.sort(key=lambda a:a[1])

    # do same again, but using a smaller list:
    r = r*0.5

# now we should have our starting point(s) or end point
# looks like all the networks remaining are converging pretty well. Need to verify our sampling spread, then (hopefully)
# test with an object nerf (use depth map or checkpoint mask to patch out parts of the array?)
# and then speed things up
# and then improve the loss function
# and then start looking at the representation + optimiser methods

print("Final shortlist:")
print(s_short)

for pose in s_short:
    updated_hypoth, hypoth_loss, fin = estimate_relative_pose(obs_img, roi, s_reinit[s_loop], obs_img_pose=pose_gt, k_fin = 512, **inerf_params)
