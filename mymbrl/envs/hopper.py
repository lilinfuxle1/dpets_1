import os
import numpy as np
from gymnasium import utils  
from gymnasium.envs.mujoco import MujocoEnv  
from gymnasium.spaces import Box  
import torch
class HopperEnv(MujocoEnv, utils.EzPickle):

    MODEL_IN, MODEL_OUT = 14, 11
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],

    }
    def __init__(self):
        utils.EzPickle.__init__(self)
        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(11,),  # qpos[1:] (5) + qvel (6) = 11
            dtype=np.float32
        )
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/hopper.xml"
        super().__init__(
            model_path=model_path,
            frame_skip=4,
            observation_space=observation_space,
        )


    def step(self, a):
        # qpos is a 1-D array; use 1-D indexing (flat) instead of 2-D
        posbefore = self.data.qpos[0]
        self.do_simulation(a, self.frame_skip)
        posafter, height, ang = self.data.qpos[0:3]
        alive_bonus = 1.0
        ob = self._get_obs()
        # reward_v = (posafter - posbefore) / self.dt
        reward_v = ob[5]
        reward_h = -3 * (ob[0] - 1.3) ** 2
        reward_c = - 1e-3 * np.square(a).sum()
        reward = reward_v + reward_h + reward_c
        reward += alive_bonus
        # reward = ob[5] * np.exp(-(ob[0] - 1.2)**2)
        # reward -= 1e-3 * np.square(a).sum()
        # s = self.state_vector()
        # done = not (np.isfinite(s).all() and (np.abs(s[2:]) < 100).all() and
        #             (height > .7) and (abs(ang) < .2))
        
        done = False
        return ob, reward, done, False, {}
    
    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return 1e-3 * np.sum(np.square(acs), axis=1)
        else:
            return 1e-3 * torch.sum(torch.square(acs), dim=1)
        
    def obs_cost_fn_cost(self, obs):

        # costs = 
        costs_v = -obs[:, 5]
        costs_h = 3 * (obs[:, 0] - 1.3) ** 2
        costs_a = -1

        return costs_v + costs_h + costs_a
    
    @staticmethod
    def obs_preproc(obs):
        return obs
        if isinstance(obs, np.ndarray):
            return np.concatenate([obs[:, :1], np.sin(obs[:, 1:5]), np.cos(obs[:, 1:5]), obs[:, 5:]], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                return torch.cat([obs[:, :, :1], torch.sin(obs[:, :, 1:5]), torch.cos(obs[:, :, 1:5]), obs[:, :, 5:]], dim=2)
            return torch.cat([obs[:, :1], torch.sin(obs[:, 1:5]), torch.cos(obs[:, 1:5]), obs[:, 5:]], dim=1)

    @staticmethod
    def obs_postproc(obs, pred):
        return pred + obs
        # pred = pred/10
        if isinstance(obs, np.ndarray):
            return np.concatenate([pred[:, :1], obs[:, 1:5] + pred[:, 1:5], pred[:, 5:6], obs[:, 6:] + pred[:, 6:]], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                return torch.cat([pred[:, :, :1], obs[:, :, 1:5] + pred[:, :, 1:5], pred[:, :, 5:6], obs[:, :, 6:] + pred[:, :, 6:]], dim=-1)
            return torch.cat([pred[:, :1], obs[:, 1:5] + pred[:, 1:5], pred[:, 5:6], obs[:, 6:] + pred[:, 6:]], dim=1)

    @staticmethod
    def targ_proc(obs, next_obs):
        return next_obs - obs
        if isinstance(obs, np.ndarray):
            ret = np.concatenate([next_obs[:, :1], next_obs[:, 1:5] - obs[:, 1:5], next_obs[:, 5:6], next_obs[:, 6:] - obs[:, 6:], ], axis=1)
        else:
            dim = obs.ndim
            if dim == 3:
                ret = torch.cat([next_obs[:, :, :1], next_obs[:, :, 1:5] - obs[:, :, 1:5], next_obs[:, :, 5:6], next_obs[:, :, 6:] - obs[:, :, 6:], ], dim=-1)
            ret = torch.cat([next_obs[:, :1], next_obs[:, 1:5] - obs[:, 1:5], next_obs[:, 5:6], next_obs[:, 6:] - obs[:, 6:], ], dim=1)
        

        # if isinstance(obs, np.ndarray):
        #     ret = np.concatenate([next_obs[:, :1], next_obs[:, 1:] - obs[:, 1:]], axis=1)
        # else:
        #     dim = obs.ndim
        #     if dim == 3:
        #         ret = torch.cat([next_obs[:, :, :1], next_obs[:, :, 1:] - obs[:, :, 1:]], dim=-1)
        #     ret = torch.cat([next_obs[:, :1], next_obs[:, 1:] - obs[:, 1:]], dim=1)
        
        return ret

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat[1:],
            np.clip(self.data.qvel.flat, -10, 10)
        ])

    def reset_model(self):
        qpos = self.init_qpos + self.np_random.uniform(low=-.005, high=.005, size=self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(low=-.005, high=.005, size=self.model.nv)
        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 2
        self.viewer.cam.distance = self.model.stat.extent * 0.75
        self.viewer.cam.lookat[2] += .8
        self.viewer.cam.elevation = -20
