from omegaconf import OmegaConf
from minestudio.online.rollout.start_manager import start_rolloutmanager
from minestudio.online.trainer.start_trainer import start_trainer

if __name__ == "__main__":
    module_name = "config"

    import importlib
    module = importlib.import_module(module_name)
    env_generator = getattr(module, "env_generator")
    policy_generator = getattr(module, "policy_generator")
    online_dict = getattr(module, "online_dict")
    online_cfg = OmegaConf.create(online_dict)

    with open("config.py", "r") as f:
        whole_config = f.read()

    start_rolloutmanager(policy_generator, env_generator, online_cfg)
    start_trainer(policy_generator, env_generator, online_cfg, whole_config)
