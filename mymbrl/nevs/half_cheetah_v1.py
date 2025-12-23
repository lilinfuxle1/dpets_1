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
    
    MODEL_IN, MODEL_OUT = 24, 18

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 20,
    }

    def __init__(self, seed=None):
        utils.EzPickle.__init__(self)

        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(18,),
            dtype=np.float32,
        )
        self._exclude_current_positions_from_observation = False

        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/half_cheetah.xml"

        super().__init__(
            model_path=model_path,
            frame_skip=5,
            observation_space=observation_space,
            render_mode=None,
        )

    def step(self, action):
        mj = self._mj_data()
        self.prev_qpos = np.copy(mj.qpos.flat)
        self.do_simulation(action, self.frame_skip)
        obs = self._get_obs()

        # control cost
        reward_ctrl = -0.1 * np.square(action).sum()
        # forward reward (use obs[0] as forward velocity)
        reward_run = obs[0] - 0.0 * np.square(obs[2])
        reward = reward_run + reward_ctrl

        # No terminal condition in MuJoCo standard half-cheetah
        terminated = False
        truncated = False
        info = {}
        return obs, float(reward), terminated, truncated, info

    # compatibility with older code that used get_x
    def get_x(self):
        mj = self._mj_data()
        return mj.qpos.flat[0]

    def _get_obs(self):
        # same observation composition as original implementation
        mj = self._mj_data()
        return np.concatenate([
            (mj.qpos.flat[:1] - self.prev_qpos[:1]) / self.dt,
            mj.qpos.flat[1:],
            mj.qvel.flat,
        ])

    def reset_model(self):
        qpos = self.init_qpos + np.random.normal(loc=0, scale=0.001, size=self.model.nq)
        qvel = self.init_qvel + np.random.normal(loc=0, scale=0.001, size=self.model.nv)
        self.set_state(qpos, qvel)
        mj = self._mj_data()
        self.prev_qpos = np.copy(mj.qpos.flat)
        return self._get_obs()

    def _mj_data(self):
        """Return the MuJoCo data object in a backend-agnostic way."""
        # Preferred: self.data (older gym wrappers)
        if hasattr(self, 'data'):
            return self.data
        # Newer wrappers may expose sim.data
        if hasattr(self, 'sim') and hasattr(self.sim, 'data'):
            return self.sim.data
        # Some bindings place data under model (rare)
        if hasattr(self, 'model') and hasattr(self.model, 'data'):
            return self.model.data
        raise AttributeError('Could not find MuJoCo data object on the env')

    # Gymnasium reset signature: returns (obs, info)
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs = self.reset_model()
        info = {}
        return obs, info

    def viewer_setup(self):
        self.viewer.cam.distance = self.model.stat.extent * 0.25
        self.viewer.cam.elevation = -55

    @staticmethod
    def obs_cost_fn_cost(obs):
        return -obs[..., 0]

    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return 0.1 * np.sum(np.square(acs), axis=-1)
        else:
            return 0.1 * torch.sum(torch.square(acs), dim=-1)

    @staticmethod
    def obs_preproc(obs):
        if isinstance(obs, np.ndarray):
            return np.concatenate([obs[..., 1:2], np.sin(obs[..., 2:3]), np.cos(obs[..., 2:3]), obs[..., 3:]], axis=-1)
        else:
            return torch.cat([obs[..., 1:2], torch.sin(obs[..., 2:3]), torch.cos(obs[..., 2:3]), obs[..., 3:]], dim=-1)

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
