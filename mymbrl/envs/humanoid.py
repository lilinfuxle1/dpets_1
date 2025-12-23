import numpy as np
from gym.envs.mujoco import mujoco_env
from gym import utils
import torch

def mass_center(model):
    mass = model.body_mass
    xpos = model.data.xipos
    return (np.sum(mass * xpos, 0) / np.sum(mass))[0]

class HumanoidEnv(MujocoEnv, utils.EzPickle):
    
    MODEL_IN, MODEL_OUT = 62, 45
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
    }
    
    def __init__(self):
        observation_space = Box(
                low=-np.inf, high=np.inf, shape=(45,), dtype=np.float64
            )
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = f"{dir_path}/assets/humanoid.xml"
        super().__init__(
            model_path=model_path,
            frame_skip=5,
            observation_space=observation_space,
        )
        utils.EzPickle.__init__(self)

    def _get_obs(self):
        data = self.model.data
        return np.concatenate([data.qpos.flat[2:],
                               data.qvel.flat])
        return np.concatenate([data.qpos.flat[2:],
                               data.qvel.flat,
                               data.cinert.flat,
                               data.cvel.flat,
                               data.qfrc_actuator.flat,
                               data.cfrc_ext.flat])

    def step(self, a):
        pos_before = mass_center(self.model, self.data)
        self.do_simulation(a, self.frame_skip)
        pos_after = mass_center(self.model, self.data)
        alive_bonus = 5.0
        data = self.data
        lin_vel_cost = 0.25 * (pos_after - pos_before) / self.opt.timestep
        quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()
        quad_impact_cost = .5e-6 * np.square(data.cfrc_ext).sum()
        quad_impact_cost = min(quad_impact_cost, 10)
        reward = lin_vel_cost - quad_ctrl_cost - quad_impact_cost + alive_bonus
        qpos = self.data.qpos
        done = bool((qpos[2] < 1.0) or (qpos[2] > 2.0))
        
        ob = self._get_obs()
        # ob = np.concatenate([
        #     np.array([reward]),
        #     ob
        # ])
        # done = False
        
        return ob, reward, done, False, dict(reward_linvel=lin_vel_cost, reward_quadctrl=-quad_ctrl_cost, reward_alive=alive_bonus, reward_impact=-quad_impact_cost)

    def reset_model(self):
        c = 0.01
        self.set_state(
            self.init_qpos + self.np_random.uniform(low=-c, high=c, size=self.model.nq),
            self.init_qvel + self.np_random.uniform(low=-c, high=c, size=self.model.nv,)
        )
        return self._get_obs()
    
    def reset(self):
        ob = super(HumanoidEnv, self).reset()
        return ob

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 1
        self.viewer.cam.distance = self.model.stat.extent * 1.0
        self.viewer.cam.lookat[2] += .8
        self.viewer.cam.elevation = -20
        
    @staticmethod
    def obs_preproc(obs):

        return obs

    @staticmethod
    def obs_postproc(obs, pred):
        return pred + obs

    @staticmethod
    def targ_proc(obs, next_obs):
        return next_obs - obs


    @staticmethod
    def ac_cost_fn_cost(acs):
        return 0
        
    def obs_cost_fn_cost(self, obs):
        ndim = obs.ndim
        if ndim == 3:
            return -obs[:, :, 0]
        return -obs[:, 0]
