"""Official AS2 velocity task with fixed PiPER+UMI inertia and an Orin64 back box."""

from mjlab.envs import ManagerBasedRlEnvCfg

from src.assets.robots.unitree_as2.as2_piper_head_constants import (
  get_as2_piper_head_robot_cfg,
)
from src.tasks.velocity.config.as2.env_cfgs import (
  unitree_as2_flat_env_cfg,
  unitree_as2_rough_env_cfg,
)


def unitree_as2_piper_head_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_as2_rough_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_as2_piper_head_robot_cfg()}
  return cfg


def unitree_as2_piper_head_flat_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_as2_flat_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_as2_piper_head_robot_cfg()}
  return cfg
