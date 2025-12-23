import numpy as np
from gymnasium import utils  
from gymnasium.envs.mujoco import MujocoEnv  
from gymnasium.spaces import Box  
import torch

class Walker2dEnv(MujocoEnv, utils.EzPickle):
    
    MODEL_IN, MODEL_OUT = 23, 17
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],

    }
    def __init__(self):
        observation_space = Box(
                low=-np.inf, high=np.inf, shape=(17,), dtype=np.float64
            )
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/walker2d.xml"
        super().__init__(
            model_path=model_path,
            frame_skip=5,
            observation_space=observation_space,
        )
        utils.EzPickle.__init__(self)




    def step(self, a):
        posbefore = self.data.qpos[0]
        self.do_simulation(a, self.frame_skip)
        posafter, height, ang = self.data.qpos[0:3]
        # alive_bonus = 1.0
        # reward = ((posafter - posbefore) / self.dt)
        # reward += alive_bonus
        # reward -= 1e-3 * np.square(a).sum()
        # done = not (height > 0.8 and height < 2.0 and
        #             ang > -1.0 and ang < 1.0)
        ob = self._get_obs()
        
        reward_a = 1.0
        reward_v = ob[8]
        reward_c = -1e-3 * np.square(a).sum()
        reward = reward_a + reward_v + reward_c
        done = not (height > 0.8 and height < 2.0 and
                    ang > -1.0 and ang < 1.0)
        # done = False
        
        return ob, reward, done, False, {'reward': reward}
    
    @staticmethod
    def ac_cost_fn_cost(acs):
        if isinstance(acs, np.ndarray):
            return 1e-3 * np.sum(np.square(acs), axis=1)
        else:
            return 1e-3 * torch.sum(torch.square(acs), dim=1)
        
    def obs_cost_fn_cost(self, obs):

        reward_v = obs[:, 8]
        reward_a = 1
        reward = reward_v + reward_a

        return -reward
    
    @staticmethod
    def obs_preproc(obs):
        dim = obs.ndim
        return obs
        if isinstance(obs, np.ndarray):
            if dim == 1:
                return np.concatenate([obs[:1], np.sin(obs[1:2]), np.cos(obs[1:2]), obs[2:]], axis=-1)
            return np.concatenate([obs[:, :1], np.sin(obs[:, 1:2]), np.cos(obs[:, 1:2]), obs[:, 2:]], axis=1)
        else:
            if dim == 3:
                return torch.cat([obs[:,:, :1], torch.sin(obs[:,:, 1:2]), torch.cos(obs[:,:, 1:2]), obs[:,:, 2:]], dim=-1)
            return torch.cat([obs[:, :1], torch.sin(obs[:, 1:2]), torch.cos(obs[:, 1:2]), obs[:, 2:]], dim=1)

    @staticmethod
    def obs_postproc(obs, pred):
        # return pred
        return pred + obs

    @staticmethod
    def targ_proc(obs, next_obs):
        # return next_obs
        return next_obs - obs

    def _get_obs(self):
        qpos = self.data.qpos
        qvel = self.data.qvel
        return np.concatenate([qpos[1:], np.clip(qvel, -10, 10)]).ravel()

    def reset_model(self):
        self.set_state(
            self.init_qpos + self.np_random.uniform(low=-.005, high=.005, size=self.model.nq),
            self.init_qvel + self.np_random.uniform(low=-.005, high=.005, size=self.model.nv)
        )
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 2
        self.viewer.cam.distance = self.model.stat.extent * 0.5
        self.viewer.cam.lookat[2] += .8
        self.viewer.cam.elevation = -20
