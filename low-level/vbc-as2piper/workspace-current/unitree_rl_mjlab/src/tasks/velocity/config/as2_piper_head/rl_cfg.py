"""Same Unitree PPO settings as AS2-only, with separate output directory."""

from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg


def unitree_as2_piper_head_ppo_runner_cfg():
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_piper_head_orin64_velocity"
  cfg.wandb_project = "as2piper-unitree-gait"
  return cfg
