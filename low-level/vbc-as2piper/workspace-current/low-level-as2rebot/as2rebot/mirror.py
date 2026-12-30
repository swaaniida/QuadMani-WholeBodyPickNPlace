"""Left-right mirror of the 755-value training observation and the 12 leg actions."""
import torch

FRAME, PRIV, HISTORY = 67, 18, 10
SWAP = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]                    # left leg <-> right leg, (hip, thigh, calf) each
LEG_SIGN = [-1., 1., 1.] * 4                                     # hip axis is X
ARM_SIGN = [-1., 1., 1., 1., -1., -1.]                           # joints 1, 5, 6 turn about axes in the symmetry plane
# roll pitch | wx wy wz | leg pos | arm pos | leg vel | arm vel | last leg action | vx vy yaw | goal xyz | unused | gait phase | clocks FL FR RL RR
INDEX = [0, 1, 2, 3, 4] + [5 + i for i in SWAP] + list(range(17, 23)) + [23 + i for i in SWAP] + list(range(35, 41)) + [41 + i for i in SWAP] + list(range(53, 63)) + [64, 63, 66, 65]
SIGN = [-1., 1., -1., 1., -1.] + LEG_SIGN + ARM_SIGN + LEG_SIGN + ARM_SIGN + LEG_SIGN + [1., -1., -1., 1., -1., 1., 1., 1., 1.] + [1.] * 5
PRIV_INDEX = [0, 1, 2, 3, 4, 5] + [6 + i for i in SWAP]          # added mass, CoM xyz, gripper mass, friction, leg motor strength
PRIV_SIGN = [1., 1., -1., 1., 1., 1.] + [1.] * 12

def legs(action):
    return action[..., SWAP] * action.new_tensor(LEG_SIGN)

SPEED_CLIP, YAW_CLIP = .2, .5       # a command above either is a walking command; must equal cfg.commands

def check(cfg):
    assert cfg.normalization.obs_scales.lin_vel == cfg.normalization.obs_scales.ang_vel == 1., 'mirror.py expects unscaled commands in the observation'
    assert (cfg.commands.lin_vel_x_clip, cfg.commands.ang_vel_yaw_clip) == (SPEED_CLIP, YAW_CLIP), 'mirror.py uses other command limits than the config'

def frame(obs, speed_clip=SPEED_CLIP, yaw_clip=YAW_CLIP):
    out = obs[..., INDEX] * obs.new_tensor(SIGN)
    # The mirrored trot is half a cycle later. While standing the phase is held at 0 for every robot.
    walking = (obs[..., 53].abs() > speed_clip) | (obs[..., 55].abs() > yaw_clip)
    out[..., 62] = torch.where(walking, torch.remainder(obs[..., 62] + .5, 1.), obs[..., 62])
    return out

def observation(obs):
    now, priv, past = obs[:, :FRAME], obs[:, FRAME:FRAME + PRIV], obs[:, FRAME + PRIV:]
    return torch.cat([frame(now), priv[:, PRIV_INDEX] * obs.new_tensor(PRIV_SIGN), frame(past.reshape(-1, HISTORY, FRAME)).reshape(len(obs), -1)], dim=1)
