"""Experiment presets. Each comparison run (A1-A4) changes exactly one setting of B0."""
import numpy as np
import json
from legged_gym.envs.manip_loco.as2_rebot_config import AS2RebotCfg, AS2RebotCfgPPO
from legged_gym.utils.helpers import class_to_dict

DEFAULTS = dict(force=150., velocity='max', stand_feet=0., lift=0., pitch=0., crouch=0, floor=0., terrain='flat', payload=.1, orientation=.08, arm_ik='vbc', iterations=5000, num_envs=6144)
PRESETS = {
    'B0': dict(),                                    # reference
    'A1': dict(force=40.),                           # VBC contact-force threshold
    'A2': dict(velocity='sym'),                      # overspeed costs as much as underspeed
    'A3': dict(stand_feet=-.5),                      # lifted-foot cost while standing
    'A4': dict(crouch=1),                            # free crouch allowance for floor goals only
    'C': dict(velocity='sym', crouch=1),             # A2 + A4, the main candidate after the CPU pilots
    'L': dict(velocity='sym', crouch=1, lift=-.3),   # C + cost for each foot lifted while standing
    'D': dict(velocity='sym', crouch=2, lift=-.3),   # L + larger crouch allowance (5 rad, 8 cm)
    'P': dict(velocity='sym', crouch=1, pitch=-2.),  # C + cost for leaning more than 15 deg
    'E': dict(velocity='sym', crouch=2, lift=-.3, pitch=-2.),  # D + P
    'G': dict(velocity='sym', crouch=2, lift=-.3, pitch=-2., floor=.3),  # E + 30% extra floor goals
    # Design review: VBC terms, a reason to lean (arm_limit) and a cost for every radian of lean, standing contact back at VBC's
    # value, and the two force terms that were zero in VBC switched off. No floor allowances and no extra floor goals.
    'V': dict(velocity='sym', arm_limit=-2., pitch=-1., pitch_free=0., stand_contact=-1., impact=0., jerk=0., arm_ik='geometry', iterations=20000),
    'R': dict(velocity='sym', crouch=1, floor=.3, terrain='mixed', iterations=20000),
}
DEFAULTS.update(phase=0, mirror=0., slip=0.)     # random first step of the trot; left-right symmetry loss in PPO; cost per m/s of sideways speed when not told to turn
DEFAULTS['leg_box'] = 'body' # frame of the goal rejection box around the front feet: body or yaw
DEFAULTS['arm_ramp'] = 0      # iterations over which arm_limit grows from 0 to full size; 3000 follows the PPO mixing ratio of the arm reward
DEFAULTS['arm_limit'] = 0.   # cost per rad when the arm IK asks for a joint angle past its limit, so the body has to help
DEFAULTS.update(stand_contact=0., pitch_free=.26, impact=-.001, jerk=-.0002)   # share of feet off the ground while standing; lean without cost [rad]; scales of feet_contact_forces and feet_jerk

DEFAULTS['arm_loss'] = 1      # 0: no PPO loss on the 6 arm outputs. The environment sets them to zero (the arm follows the IK), so their loss is only noise for the shared network
DEFAULTS['lr'] = 2e-4       # fixed PPO learning rate (VBC); also replaces the saved rate when a run continues from a checkpoint
DEFAULTS['mixing'] = 1.      # share of the arm advantage added to the legs' once the ramp over the first 3000 iterations is complete (VBC: 1)
DEFAULTS.update(lam=.95, gamma=.99, steps=24)       # GAE lambda, discount and policy steps per iteration (VBC: .95, .99, 24)
DEFAULTS['adv_norm'] = 'joint'  # 'joint': one mean and std for the leg and arm advantages together (VBC); 'each': separately
DEFAULTS['critic_state'] = 0   # 1: the value function also sees simulator state (body velocity and height, feet, goal timing, EE error); the policy does not
DEFAULTS['pitch_stiff'] = 0.   # >0: pitch cost grows with the square of the error, equal to the plain cost at this error [deg]; straight beyond twice this error. 0: plain
DEFAULTS['pitch_ref_far'] = 0. # wanted lean for ground goals at least .55 m ahead of the arm base [deg], growing from pitch_ref at .35 m; 0: pitch_ref at every distance. Needs pitch_ref
DEFAULTS['delay_from'] = 10000 # iteration from which actions reach the robot one policy step late (VBC: 10000)
DEFAULTS['arm_drive'] = 'vbc'   # 'mit': gains the DM motors accept in MIT mode (kd at most 5), 120/5 and 30/2 as on the B601-DM (physicalai plugin), stiffness drawn between .35 and 2 of that, which spans the gains of other arms with these motors
DEFAULTS['wrist_camera'] = 0   # 1: model with the wrist camera and its mount, .102 kg
DEFAULTS['leg_friction'] = 0.  # largest Coulomb friction of a leg joint [Nm]
DEFAULTS['pitch_ref'] = 0.     # wanted forward lean for goals on the ground [deg], falling to 0 for goals 0.6 m high; the pitch cost counts from it

DEFAULTS['yaw_avg'] = 0.       # scale on the size of the mean yaw rate error over the last .5 s, e.g. -.5; 0: off
DEFAULTS['yaw_weight'] = .5    # scale of the yaw rate tracking reward; .5: VBC

def options(preset, overrides=None):
    result = {**DEFAULTS, **PRESETS[preset]}
    result.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return result

def configs(opt, seed=1):
    # Fresh subclasses, so building one config never changes another.
    class Env(AS2RebotCfg):
        class env(AS2RebotCfg.env): pass
        class goal_ee(AS2RebotCfg.goal_ee):
            class ranges(AS2RebotCfg.goal_ee.ranges): pass
        class domain_rand(AS2RebotCfg.domain_rand): pass
        class control(AS2RebotCfg.control): pass
        class asset(AS2RebotCfg.asset): pass
        class terrain(AS2RebotCfg.terrain): pass
        class rewards(AS2RebotCfg.rewards):
            class scales(AS2RebotCfg.rewards.scales): pass
    class Train(AS2RebotCfgPPO):
        class runner(AS2RebotCfgPPO.runner): pass
        class policy(AS2RebotCfgPPO.policy): pass
        class algorithm(AS2RebotCfgPPO.algorithm): pass
    env, train = Env(), Train()
    train.runner.num_steps_per_env = int(opt.get('steps', 24))
    env.seed = train.seed = seed
    env.env.action_delay_warmup_steps = int(opt.get('delay_from', 10000)) * train.runner.num_steps_per_env   # runs started earlier have no such option
    env.env.num_envs = int(opt['num_envs']); train.runner.max_iterations = int(opt['iterations'])
    env.rewards.scales.arm_limit = float(opt['arm_limit'])
    env.rewards.arm_limit_ramp_steps = int(opt.get('arm_ramp', 0)) * train.runner.num_steps_per_env     # runs started earlier have no such option
    env.rewards.max_contact_force = float(opt['force'])
    env.rewards.scales.stand_no_contact = float(opt['stand_contact'])
    env.rewards.scales.feet_contact_forces = float(opt['impact']); env.rewards.scales.feet_jerk = float(opt['jerk'])
    if opt['velocity'] == 'sym':
        env.rewards.scales.tracking_lin_vel_sym = env.rewards.scales.tracking_lin_vel_max
        env.rewards.scales.tracking_lin_vel_max = 0.
    elif opt['velocity'] != 'max': raise ValueError(opt['velocity'])
    env.rewards.scales.stand_feet_height = float(opt['stand_feet'])
    env.rewards.scales.stand_feet_lift = float(opt['lift']); env.rewards.scales.pitch_excess = float(opt['pitch']); env.rewards.pitch_free = float(opt['pitch_free']); env.rewards.pitch_ref = float(np.deg2rad(opt.get('pitch_ref', 0.)))
    if int(opt.get('critic_state', 0)): env.env.critic_state = True; train.policy.num_critic_state = 20
    env.rewards.pitch_stiff = float(np.deg2rad(opt.get('pitch_stiff', 0.))); assert env.rewards.pitch_stiff >= 0
    env.rewards.pitch_ref_far = float(np.deg2rad(opt.get('pitch_ref_far', 0.))); assert env.rewards.pitch_ref_far == 0 or env.rewards.pitch_ref > 0, 'pitch_ref_far needs pitch_ref'
    if opt['crouch']: env.rewards.floor_posture_slack, env.rewards.floor_height_slack = {1: (3., .04), 2: (5., .08)}[int(opt['crouch'])]
    env.control.arm_ik = str(opt['arm_ik'])
    if opt.get('arm_drive', 'vbc') == 'mit':
        env.control.arm_drive_stiffness = [120.] * 3 + [30.] * 3; env.control.arm_drive_damping = [5.] * 3 + [2.] * 3
        env.control.arm_drive_scale_damping = False; env.domain_rand.arm_motor_strength_range = [.35, 2.]
    elif opt.get('arm_drive', 'vbc') != 'vbc': raise ValueError(opt['arm_drive'])
    if int(opt.get('wrist_camera', 0)): env.asset.file = AS2RebotCfg.asset.file.replace('training.urdf', 'training_camera.urdf')
    env.domain_rand.leg_friction_range = [0., float(opt.get('leg_friction', 0.))]
    env.env.random_start_phase = bool(opt['phase']); train.runner.mirror_loss_coef = float(opt['mirror']); train.runner.arm_loss = bool(opt['arm_loss'])
    train.algorithm.learning_rate = float(opt.get('lr', 2e-4)); train.algorithm.mixing_schedule = [float(opt.get('mixing', 1.)), 0, 3000]
    train.algorithm.lam, train.algorithm.gamma = float(opt.get('lam', .95)), float(opt.get('gamma', .99)); train.runner.adv_norm = str(opt.get('adv_norm', 'joint'))
    env.rewards.scales.penalty_lin_vel_y = float(opt['slip'])
    env.rewards.scales.tracking_ang_vel = float(opt.get('yaw_weight', .5)); assert env.rewards.scales.tracking_ang_vel >= 0, 'yaw_weight is a reward'
    env.rewards.scales.yaw_average = float(opt.get('yaw_avg', 0.)); assert env.rewards.scales.yaw_average <= 0, 'yaw_avg is a cost, so 0 or negative'
    env.goal_ee.floor_fraction = float(opt['floor'])
    env.goal_ee.leg_box_frame = {'body': 'body', 'yaw': 'yaw'}[opt.get('leg_box', 'body')]     # runs started earlier have no such option
    env.domain_rand.gripper_added_mass_range = [0., float(opt['payload'])]
    for axis in 'rpy': setattr(env.goal_ee.ranges, 'delta_orn_' + axis, [-float(opt['orientation']), float(opt['orientation'])])
    if opt['terrain'] in ('mixed', 'mixed_trimesh'):        # 40% flat tiles, bumps up to 6 cm (VBC 10 cm scaled by standing height)
        env.terrain.mesh_type = 'heightfield' if opt['terrain'] == 'mixed' else 'trimesh'; env.terrain.height = [0., .06]; env.terrain.flat_fraction = .4
    elif opt['terrain'] == 'rough':      # original VBC roughness as a heightfield: contact forces are complete on the GPU
        env.terrain.mesh_type = 'heightfield'; env.terrain.height = [0., .1]
    elif opt['terrain'] == 'vbc':        # original VBC roughness, 0-10 cm
        env.terrain.mesh_type = 'trimesh'; env.terrain.height = [0., .1]
    elif opt['terrain'] != 'flat': raise ValueError(opt['terrain'])
    return env, train

def serial(value): return value.tolist() if hasattr(value, 'tolist') else str(value)
def canonical(value): return json.dumps(value, sort_keys=True, default=serial)

def difference(a, b, path=''):
    """Flat list of settings that differ between two config dictionaries."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b), key=str): out += difference(a.get(key), b.get(key), path + '/' + str(key))
        return out
    return [] if canonical(a) == canonical(b) else [(path, a, b)]

def preset_differences(preset):
    left, right = configs(options('B0')), configs(options(preset))
    return sum((difference(json.loads(canonical(class_to_dict(x))), json.loads(canonical(class_to_dict(y)))) for x, y in zip(left, right)), [])
