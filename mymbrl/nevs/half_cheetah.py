from __future__ import division
from __future__ import print_function
from __future__ import absolute_import

import os
from gymnasium.spaces import Box  
import numpy as np
from gymnasium.envs.mujoco import MujocoEnv

from gymnasium import utils
import torch


class HalfCheetahEnv(MujocoEnv, utils.EzPickle):
    
    MODEL_IN, MODEL_OUT = 23, 17

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 20,
    }

    def __init__(self, seed=None):
        utils.EzPickle.__init__(self)

        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(17,),
            dtype=np.float32,
        )
        self._forward_reward_weight = 1

        self._ctrl_cost_weight = 0.1

        self._reset_noise_scale = 0.1
        self._exclude_current_positions_from_observation = True

        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/half_cheetah.xml"

        super().__init__(
            model_path=model_path,
            frame_skip=5,
            observation_space=observation_space,
            render_mode=None,
        )


    
    def control_cost(self, action):
        control_cost = self._ctrl_cost_weight * np.sum(np.square(action))
        return control_cost

    def step(self, action):
        x_position_before = self.data.qpos[0]
        self.do_simulation(action, self.frame_skip)
        x_position_after = self.data.qpos[0]
        x_velocity = (x_position_after - x_position_before) / self.dt

        ctrl_cost = self.control_cost(action)

        forward_reward = self._forward_reward_weight * x_velocity

        observation = self._get_obs()
        reward = forward_reward - ctrl_cost
        terminated = False
        info = {
            "x_position": x_position_after,
            "x_velocity": x_velocity,
            "reward_run": forward_reward,
            "reward_ctrl": -ctrl_cost,
        }

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return observation, reward, terminated, False, info

    def _get_obs(self):
        position = self.data.qpos.flat.copy()
        velocity = self.data.qvel.flat.copy()

        if self._exclude_current_positions_from_observation:
            position = position[1:]

        observation = np.concatenate((position, velocity)).ravel()
        return observation

    def reset_model(self):
        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )
        qvel = (
            self.init_qvel
            + self._reset_noise_scale * self.np_random.standard_normal(self.model.nv)
        )

        self.set_state(qpos, qvel)

        observation = self._get_obs()
        return observation
        
    @staticmethod
    def obs_cost_fn_cost(obs):
        return -obs[..., 8]

    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return 0.1 * np.sum(np.square(acs), axis=-1)
        else:
            return 0.1 * torch.sum(torch.square(acs), dim=-1)
        
    @staticmethod
    def obs_preproc(obs):
        dim = obs.ndim
        if isinstance(obs, np.ndarray):
            return np.concatenate([obs[..., 0:1], np.sin(obs[..., 1:2]), np.cos(obs[..., 1:2]), obs[..., 2:]], axis=-1)
        else:
            return torch.cat([obs[..., 0:1], torch.sin(obs[..., 1:2]), torch.cos(obs[..., 1:2]), obs[..., 2:]], dim=-1)

    @staticmethod
    def obs_postproc(obs, pred):
        if isinstance(obs, np.ndarray):
            return np.concatenate([pred[..., :1], obs[..., 1:] + pred[..., 1:]], axis=-1)
        else:
            return torch.cat([pred[..., :1], obs[..., 1:] + pred[..., 1:]], dim=-1)

    @staticmethod
    def targ_proc(obs, next_obs):
        if isinstance(obs, np.ndarray):
            return np.concatenate([next_obs[..., :1], next_obs[..., 1:] - obs[..., 1:]], axis=-1)
        else:
            return torch.cat([next_obs[..., :1], next_obs[..., 1:] - obs[..., 1:]], dim=-1)
