from __future__ import division
from __future__ import print_function
from __future__ import absolute_import

import os

import numpy as np
from gymnasium import utils  
from gymnasium.envs.mujoco import MujocoEnv  
from gymnasium.spaces import Box  
import torch

class Reacher3DEnv(MujocoEnv, utils.EzPickle):

    MODEL_IN, MODEL_OUT = 24, 17
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],

    }   
    def __init__(self):
        self.viewer = None
        utils.EzPickle.__init__(self)
        observation_space = Box(
                low=-np.inf, high=np.inf, shape=(17,), dtype=np.float64
            )
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/walker2d.xml"

        self.goal = np.zeros(3)

        super().__init__(
            model_path=model_path,
            frame_skip=2,
            observation_space=observation_space,
        )

    def step(self, a):
        self.do_simulation(a, self.frame_skip)
        ob = self._get_obs()
        reward = -np.sum(np.square(self.get_EE_pos(ob[None]) - self.goal))
        reward -= 0.01 * np.square(a).sum()
        done = False
        return ob, reward, done, False, dict(reward_dist=0, reward_ctrl=0)

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 1
        self.viewer.cam.distance = 2.5
        self.viewer.cam.elevation = -30
        self.viewer.cam.azimuth = 270

    def reset_model(self):
        qpos, qvel = np.copy(self.init_qpos), np.copy(self.init_qvel)
        qpos[-3:] += np.random.normal(loc=0, scale=0.1, size=[3])
        qvel[-3:] = 0
        self.goal = qpos[-3:]
        self.set_state(qpos, qvel)
        return self._get_obs()

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat,
            self.data.qvel.flat[:-3],
        ])

    def get_EE_pos(self, states):
        theta1, theta2, theta3, theta4, theta5, theta6, theta7 = \
            states[:, :1], states[:, 1:2], states[:, 2:3], states[:, 3:4], states[:, 4:5], states[:, 5:6], states[:, 6:]

        rot_axis = np.concatenate([np.cos(theta2) * np.cos(theta1), np.cos(theta2) * np.sin(theta1), -np.sin(theta2)],
                                  axis=1)
        rot_perp_axis = np.concatenate([-np.sin(theta1), np.cos(theta1), np.zeros(theta1.shape)], axis=1)
        cur_end = np.concatenate([
            0.1 * np.cos(theta1) + 0.4 * np.cos(theta1) * np.cos(theta2),
            0.1 * np.sin(theta1) + 0.4 * np.sin(theta1) * np.cos(theta2) - 0.188,
            -0.4 * np.sin(theta2)
        ], axis=1)

        for length, hinge, roll in [(0.321, theta4, theta3), (0.16828, theta6, theta5)]:
            perp_all_axis = np.cross(rot_axis, rot_perp_axis)
            x = np.cos(hinge) * rot_axis
            y = np.sin(hinge) * np.sin(roll) * rot_perp_axis
            z = -np.sin(hinge) * np.cos(roll) * perp_all_axis
            new_rot_axis = x + y + z
            new_rot_perp_axis = np.cross(new_rot_axis, rot_axis)
            new_rot_perp_axis[np.linalg.norm(new_rot_perp_axis, axis=1) < 1e-30] = \
                rot_perp_axis[np.linalg.norm(new_rot_perp_axis, axis=1) < 1e-30]
            new_rot_perp_axis /= np.linalg.norm(new_rot_perp_axis, axis=1, keepdims=True)
            rot_axis, rot_perp_axis, cur_end = new_rot_axis, new_rot_perp_axis, cur_end + length * new_rot_axis

        return cur_end
    
    @staticmethod
    def obs_postproc(obs, pred):
        return obs + pred
    
    @staticmethod
    def obs_preproc(obs):
        return obs

    @staticmethod
    def targ_proc(obs, next_obs):
        return next_obs - obs

    def obs_cost_fn_cost(self, obs):
        if isinstance(obs, np.ndarray):
            return np.sum(np.square(self.get_ee_pos(obs, are_tensors=False) - self.goal), axis=-1)
        else:
            if obs.ndim == 3:
                old_shape = obs.shape
                obs = obs.reshape(-1, old_shape[2])
                mid_obs = torch.sum(torch.square(self.get_ee_pos_torch(obs) - torch.tensor(self.goal, device=obs.device)), dim=-1)
                return mid_obs.reshape(old_shape[0], old_shape[1], -1)
            return torch.sum(torch.square(self.get_ee_pos_torch(obs) - torch.tensor(self.goal, device=obs.device)), dim=-1)

    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return 0.01 * np.sum(np.square(acs), axis=-1)
        else:
            return 0.01 * torch.sum(torch.square(acs), dim=-1)
        
    @staticmethod
    def get_ee_pos_torch(states):
        
        theta1, theta2, theta3, theta4, theta5, theta6, theta7 = \
            states[:, :1], states[:, 1:2], states[:, 2:3], states[:, 3:4], states[:, 4:5], states[:, 5:6], states[:, 6:]

        rot_axis = torch.cat([torch.cos(theta2) * torch.cos(theta1), torch.cos(theta2) * torch.sin(theta1), -torch.sin(theta2)],
                                dim=1)

        rot_perp_axis = torch.cat([-torch.sin(theta1), torch.cos(theta1), torch.zeros(theta1.shape, device=states.device)], dim=1)
        cur_end = torch.cat([
            0.1 * torch.cos(theta1) + 0.4 * torch.cos(theta1) * torch.cos(theta2),
            0.1 * torch.sin(theta1) + 0.4 * torch.sin(theta1) * torch.cos(theta2) - 0.188,
            -0.4 * torch.sin(theta2)
        ], dim=1)

        for length, hinge, roll in [(0.321, theta4, theta3), (0.16828, theta6, theta5)]:
            perp_all_axis = torch.cross(rot_axis, rot_perp_axis)
            x = torch.cos(hinge) * rot_axis
            y = torch.sin(hinge) * torch.sin(roll) * rot_perp_axis
            z = -torch.sin(hinge) * torch.cos(roll) * perp_all_axis
            new_rot_axis = x + y + z
            new_rot_perp_axis = torch.cross(new_rot_axis, rot_axis)
            new_rot_perp_axis[new_rot_perp_axis.norm(dim=1) < 1e-30] = \
                rot_perp_axis[new_rot_perp_axis.norm(dim=1) < 1e-30]
            new_rot_perp_axis /= new_rot_perp_axis.norm(dim=1, keepdim=True)
            rot_axis, rot_perp_axis, cur_end = new_rot_axis, new_rot_perp_axis, cur_end + length * new_rot_axis

        return cur_end