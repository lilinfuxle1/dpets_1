import numpy as np
import os
import numpy as np
from gymnasium import utils  
from gymnasium.envs.mujoco import MujocoEnv  
from gymnasium.spaces import Box  
import random
import torch

class AntEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
            "rgbd_tuple",
        ],
    }
    MODEL_IN, MODEL_OUT = 35, 27

    def __init__(self, seed=None):
        utils.EzPickle.__init__(self)
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(27,),  # 原始观测维度
            dtype=np.float32
        )
        self._exclude_current_positions_from_observation = True
        self._include_cfrc_ext_in_observation = False
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(dir_path, "assets", "ant.xml")
        super().__init__(
            model_path=model_path,
            frame_skip=5,
            observation_space=observation_space,
        )



    def step(self, a):
        xposbefore = self.get_body_com("torso")[0]
        self.do_simulation(a, self.frame_skip)
        xposafter = self.get_body_com("torso")[0]
        # forward_reward = (xposafter - xposbefore)/self.dt
        # ctrl_cost = .5 * np.square(a).sum()
        # contact_cost = 0.5 * 1e-3 * np.sum(
        #     np.square(np.clip(self.model.data.cfrc_ext, -1, 1)))
        # survive_reward = 1.0
        # reward = forward_reward - ctrl_cost - contact_cost + survive_reward
        state = self.state_vector()
        notdone = np.isfinite(state).all() \
            and state[2] >= 0.2 and state[2] <= 1.0
        ob = self._get_obs()
        reward_v = ob[13]
        reward_h = -3 * (ob[0] - 0.57) ** 2
        reward_c = - 1e-1 * np.square(a).sum()
        reward_s = 1
        reward = reward_v + reward_h + reward_c + reward_s
        done = not notdone
        return ob, reward, done, False, dict(
            reward=reward,
            reward_forward=reward_v,
            reward_ctrl=reward_c,
            reward_contact=0,
            reward_survive=reward_c)

    def obs_cost_fn_cost(self, obs):
        ndim = obs.ndim
        if ndim == 3:
            reward_v = obs[:, :, 13]
            reward_h = -3 * (obs[:, :, 0] - 0.57) ** 2
        else: 
            reward_v = obs[:, 13]
            reward_h = -3 * (obs[:, 0] - 0.57) ** 2
        reward_s = 1
        reward = reward_v + reward_h + reward_s
        return -reward

    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return .1 * np.sum(np.square(acs), axis=1)
        else:
            return .1 * torch.sum(torch.square(acs), dim=1)

    @staticmethod
    def obs_preproc(obs):
        return obs
        if isinstance(obs, np.ndarray):
            return np.concatenate([obs[:, :1], np.sin(obs[:, 1:13]), np.cos(obs[:, 1:13]), np.sin(obs[:, 19:27]), np.cos(obs[:, 19:27]), obs[:, 13:19]], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                return torch.cat([obs[:, :, :1], torch.sin(obs[:, :, 1:13]), torch.cos(obs[:, :, 1:13]), torch.sin(obs[:, :, 19:27]), torch.cos(obs[:, :, 19:27]), obs[:, :, 13:19]], dim=2)
            return torch.cat([obs[:, :1], torch.sin(obs[:, 1:13]), torch.cos(obs[:, 1:13]), torch.sin(obs[:, 19:27]), torch.cos(obs[:, 19:27]), obs[:, 13:19]], dim=1)

    @staticmethod
    def obs_postproc(obs, pred):
        if isinstance(obs, np.ndarray):
            return np.concatenate([pred[:, :1], obs[:, 1:13] + pred[:, 1:13], pred[:, 13:14], obs[:, 14:] + pred[:, 14:]], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                return torch.cat([pred[:, :, :1], obs[:, :, 1:13] + pred[:, :, 1:13], pred[:, :, 13:14], obs[:, :, 14:] + pred[:, :, 14:]], dim=-1)
            return torch.cat([pred[:, :1], obs[:, 1:13] + pred[:, 1:13], pred[:, 13:14], obs[:, 14:] + pred[:, 14:]], dim=1)

    @staticmethod
    def targ_proc(obs, next_obs):
        if isinstance(obs, np.ndarray):
            return np.concatenate([next_obs[:, :1], next_obs[:, 1:13] - obs[:, 1:13], next_obs[:, 13:14], next_obs[:, 14:] - obs[:, 14:]], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                return torch.cat([next_obs[:, :, :1], next_obs[:, :, 1:13] - obs[:, :, 1:13], next_obs[:, :, 13:14], next_obs[:, :, 14:] - obs[:, :, 14:]], dim=-1)
            return torch.cat([next_obs[:, :1], next_obs[:, 1:13] - obs[:, 1:13], next_obs[:, 13:14], next_obs[:, 14:] - obs[:, 14:]], dim=1)

    
    def _get_obs(self):

        # print('self.model.data.qpos.flat[2:]', len(self.model.data.qpos.flat[2:]))
        # 13
        # print('self.model.data.qvel.flat', len(self.model.data.qvel.flat))
        # 14
        
        return np.concatenate([
            self.data.qpos.flat[2:],
            self.data.qvel.flat,
            # np.clip(self.model.data.cfrc_ext, -1, 1).flat,
        ])

    def reset_model(self):
        qpos = self.init_qpos + self.np_random.uniform(size=self.nq, low=-.1, high=.1)
        qvel = self.init_qvel + self.np_random.randn(self.nv) * .1
        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.distance = self.stat.extent * 0.5
