"""AS2 + reBot B601-DM + Thor low frame. VBC (B1Z1) values unless the hardware or a test requires a change."""
import json
import math
from pathlib import Path
from .b1z1_config import B1Z1RoughCfg, B1Z1RoughCfgPPO

HW = json.loads((Path(__file__).resolve().parents[3] / 'hardware.json').read_text())
STAND = .3244069024                 # nominal base height with [0, .8, -1.6] legs [m]
ARM_BASE = [.098, 0., .12501]       # rebot_joint1 origin in base_link [m]
CENTER_Z = STAND + ARM_BASE[2]      # goal-sphere centre above local ground [m]
LEGS = ('FL', 'FR', 'RL', 'RR'); JOINTS = ('hip', 'thigh', 'calf')


class AS2RebotCfg(B1Z1RoughCfg):
    class env(B1Z1RoughCfg.env):
        observe_foot_contacts = False
        observe_gait_commands = True
        num_proprio = 67
        num_observations = num_proprio * (B1Z1RoughCfg.env.history_len + 1) + B1Z1RoughCfg.env.num_priv
        num_gripper_joints = 2
        env_spacing = 3.
        stop_update_goal = False
        pitch_control = False
        random_start_phase = False              # option phase: first trot step with FL+RR or FR+RL at random
        action_delay = 1                        # VBC effective schedule: 0 -> 1 policy step
        action_delay_warmup_steps = 10000 * 24

    class init_state(B1Z1RoughCfg.init_state):
        pos = [0., 0., STAND + .002]
        default_joint_angles = {
            **{leg + '_' + joint + '_joint': angle for leg in LEGS for joint, angle in zip(JOINTS, (0., .8, -1.6))},
            **{'rebot_joint%d' % i: angle for i, angle in enumerate([0., -1.402, -.666, -.642, 0., 0.], 1)},
            'rebot_finger_left': .045, 'rebot_finger_right': -.045}

    class asset(B1Z1RoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/as2rebot/urdf/as2rebot_training.urdf'
        gripper_name = 'rebot_end_link'         # origin at the fingertips, +X = approach
        penalize_contacts_on = ['thigh', 'base_link', 'calf']
        arm_base_offset = ARM_BASE
        arm_dof_names = ['rebot_joint%d' % i for i in range(1, 7)] + ['rebot_finger_left', 'rebot_finger_right']

    class control(B1Z1RoughCfg.control):
        stiffness = {**{j + '_joint': g for j, g in zip(JOINTS, HW['kp'])}, 'rebot': 5.}
        damping = {**{j + '_joint': g for j, g in zip(JOINTS, HW['kd'])}, 'rebot': .5}
        leg_armature = HW['armature']
        # VBC position drives. NOT identified reBot driver gains; effort limits come from the URDF (27 / 7 Nm).
        arm_drive_stiffness = 400.
        arm_drive_damping = 40.
        arm_drive_scale_damping = True          # motor strength scales stiffness and damping together
        arm_integral_torque = [3., 3., 3., 1., 1., 1.]    # gravity: largest torque the integral may add [Nm]
        gripper_drive_stiffness = 400.
        gripper_drive_damping = 40.
        arm_command_velocity_limit = 3.
        arm_command_acceleration_limit = None
        arm_command_delay_steps = 0
        # vbc: original IK. geometry: Jacobian at the fingertips, true rotation error, joint limits inside the IK.
        # integral: geometry + slow integral on the joint target. full: also follows the goal velocity and cancels body roll/pitch rate.
        # gravity: geometry + gravity torque of the nominal arm + small integral (arm_control.md).
        arm_ik = 'vbc'
        arm_ik_integral_gain = .05              # per 50 Hz step; critically damped for damping / stiffness = 0.1 s

    class goal_ee(B1Z1RoughCfg.goal_ee):
        arm_induced_pitch = .6
        orientation_roll_offset = 0.
        # Body, head and neck in front of the arm and the Thor pack behind it, relative to the arm base.
        collision_lower_limits = [-.30, -.112, -.20]
        collision_upper_limits = [.25, .112, .05]
        # Below the body: front legs (feet at x .21, |y| .165 m) and floor the folded arm cannot reach.
        leg_box_lower = [-.40, -.25, -CENTER_Z - .1]
        leg_box_upper = [.25, .25, -.20]
        leg_box_frame = 'body'                  # body: tilts with the robot (runs up to 2026-12-30). yaw: fixed to the ground, as in VBC
        underground_limit = -CENTER_Z
        floor_fraction = 0.                     # extra draws near the ground inside the same sphere
        floor_height = [.02, .15]

        class sphere_center:
            height_roll_pitch_invariant = True
            x_offset = ARM_BASE[0]
            y_offset = 0.
            z_invariant_offset = CENTER_Z

        class ranges:
            init_pos_start = [.5168, .5062, 0.]
            init_pos_end = [.5168, .5062, 0.]
            pos_l = [.35, .70]
            pos_p = [-math.pi / 2.5, math.pi / 3.]
            pos_y = [-1.2, 1.2]
            height_above_ground = [.02, CENTER_Z + .70 * math.sin(math.pi / 3.)]
            delta_orn_r = [-.08, .08]
            delta_orn_p = [-.08, .08]
            delta_orn_y = [-.08, .08]
            final_tracking_ee_reward = .55

    class domain_rand(B1Z1RoughCfg.domain_rand):
        arm_motor_strength_range = [1., 1.]
        leg_friction_range = [0., 0.]           # Coulomb friction of each leg joint [Nm], option leg-friction
        added_mass_range = HW['added_base_mass_kg']
        added_com_range_x = [-HW['base_com_half_range_m'][0], HW['base_com_half_range_m'][0]]
        added_com_range_y = [-HW['base_com_half_range_m'][1], HW['base_com_half_range_m'][1]]
        added_com_range_z = [-HW['base_com_half_range_m'][2], HW['base_com_half_range_m'][2]]
        max_push_vel_xy = HW['max_push_velocity_m_s']
        standing_push_multiplier = 2.5

    class termination(B1Z1RoughCfg.termination):
        height_reference = 'terrain'

    class terrain(B1Z1RoughCfg.terrain):
        mesh_type = 'plane'
        trimesh_chunk = 160                     # cells per side of one collision mesh (8 m)
        hf2mesh_method = 'none'                 # meshes are built per chunk in _create_trimesh
        flat_fraction = 0.

    class guard:                                # a robot beyond these limits has a broken simulation state (state_guard.py)
        # Second number: largest value in 750,000 robot steps on the CPU, untrained and 200-400 iteration policies, flat and rough.
        # The events that spoiled a rough-ground run needed at least 615 rad/s, 224 m/s or 1,800 rad/s per joint (finite_guard.md).
        base_lin_vel = 20.                      # m/s, also its change in one policy step; 2.1
        base_ang_vel = 100.                     # rad/s, also its change in one policy step; 10
        joint_vel_ratio = 20.                   # times the URDF joint speed, also its change in one policy step; 4.7
        joint_pos_excess = 1.                   # rad past a joint limit; 0
        body_lin_vel = 100.                     # m/s per axis, any link; 13
        body_ang_vel = 500.                     # rad/s per axis, any link; 46
        contact_force = 2e5                     # N per axis, any link; 7.4e3
        height = 5.                             # m above or below the ground under the body; .52
        reward = 10.                            # leg or arm reward of one step; .45. Catches what the limits above let through together
        max_share = 1e-3                        # stop when more robot steps than this are broken ...
        max_iterations = 10                     # ... in this many iterations in a row
        max_share_once = .05                    # or in a single iteration

    class rewards(B1Z1RoughCfg.rewards):
        base_height_target = STAND
        feet_height_target = .18                # 0.30 m on B1, scaled by standing height
        max_contact_force = 150.                # net contact force norm [N]
        foot_radius = .028
        floor_posture_slack = 0.                # option A4 [rad, sum of 12 leg joints]
        floor_height_slack = 0.                 # option A4 [m]
        arm_limit_margin = .1                   # arm_limit: free distance kept to each arm joint limit [rad]
        arm_limit_ramp_steps = 0                # arm_limit grows linearly over this many policy steps; 0: full size from the start
        pitch_free = .26                        # option P, lean without cost [rad]
        pitch_ref = 0.                          # forward lean wanted for goals on the ground [rad]; pitch_excess then counts from it
        pitch_stiff = 0.                        # >0: the pitch cost pulls back harder the larger the error; equal to the plain cost at this error [rad]
        pitch_ref_far = 0.                      # the same for goals at least .55 m ahead of the arm base [rad]; 0: pitch_ref at every distance
        pitch_ref_near_far = [.35, .55]         # horizontal goal distances between which the wanted lean grows [m]
        pitch_ref_height = .60                  # goal height above ground from which the wanted lean is zero [m]

        class scales(B1Z1RoughCfg.rewards.scales):
            foot_contacts_z = 0.                # legacy term, needs foot force sensors
            tracking_lin_vel_sym = 0.
            stand_feet_height = 0.
            arm_limit = 0.                      # option arm-limit [per rad past the margin]
            pitch_excess = 0.                   # option P [per rad beyond pitch_free]
            stand_feet_lift = 0.                # option L [per lifted foot]
            stand_no_contact = 0.               # option V [share of feet off the ground while standing]
            yaw_average = 0.                    # option yaw_avg [per rad/s of the mean yaw rate error over .5 s]


class AS2RebotCfgPPO(B1Z1RoughCfgPPO):
    class runner(B1Z1RoughCfgPPO.runner):
        experiment_name = 'as2rebot'
        resume = False
