import importlib

def get_item(name):
    dict = {
        "cartpole_model": "CartpoleModel"
        ,"pusher_model": "PusherModel"
        ,"ant_model": "AntModel"
        ,"hopper_model": "HopperModel"
        ,"walker2d_model": "Walker2dModel"
        ,"humanoid_model": "HumanoidModel"
        ,"walk2d_model": "Walk2DModel"
        ,"half_cheetah_model": "HalfCheetahModel"
    }
    module = importlib.import_module("mymbrl.models."+name)
    module_class = getattr(module, dict[name])
    return module_class
    