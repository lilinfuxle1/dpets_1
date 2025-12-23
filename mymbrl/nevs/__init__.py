# from .cartpole import CartpoleEnv
# from .half_cheetah import HalfCheetahEnv
# from .pusher import PusherEnv
# from .reacher import Reacher3DEnv
import importlib

def get_item(name):
    dict = {
        "cartpole": "CartpoleEnv"
        , "half_cheetah": "HalfCheetahEnv"
        , "pusher": "PusherEnv"
        , "ant": "AntEnv"
        , "hopper": "HopperEnv"
        ,"walker2d": "Walker2dEnv"
        ,"humanoid": "HumanoidEnv"
        ,"half_cheetah_v1": "HalfCheetahEnv"
        ,"pusher_2": "PusherEnv"

    }

    module = importlib.import_module("mymbrl.envs."+name)
    module_class = getattr(module, dict[name])
    return module_class