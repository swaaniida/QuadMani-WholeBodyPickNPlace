"""PD and reset settings for the AS2 + PiPER + UMI port."""

from ..widowGo1.widowGo1_config import WidowGo1RoughCfg


class AS2PiPERRoughCfg(WidowGo1RoughCfg):
    class asset(WidowGo1RoughCfg.asset):
        file = (
            "{LEGGED_GYM_ROOT_DIR}/resources/robots/as2piper/urdf/"
            "as2piper_center_umi_orin64.urdf"
        )

    class init_state(WidowGo1RoughCfg.init_state):
        pos = [0.0, 0.0, 0.40]
        # Preserve the specified reset posture, including the UMI opening.
        dof_pos_reset_scale = (1.0, 1.0)
        default_joint_angles = {
            # Unitree AS2 mjlab initial state.
            "FL_hip_joint": -0.1,
            "FL_thigh_joint": 0.9,
            "FL_calf_joint": -1.8,
            "FR_hip_joint": 0.1,
            "FR_thigh_joint": 0.9,
            "FR_calf_joint": -1.8,
            "RL_hip_joint": -0.1,
            "RL_thigh_joint": 0.9,
            "RL_calf_joint": -1.8,
            "RR_hip_joint": 0.1,
            "RR_thigh_joint": 0.9,
            "RR_calf_joint": -1.8,
            # Folded pose candidate for the center-mounted arm.
            "piper_joint1": 0.0,
            "piper_joint2": 0.76,
            "piper_joint3": -0.89,
            "piper_joint4": 0.0,
            "piper_joint5": 0.45,
            "piper_joint6": 0.0,
            "piper_gripper_joint1": 0.049,
            "piper_gripper_joint2": -0.049,
        }

    class control(WidowGo1RoughCfg.control):
        # The AgileX J6 MIT example supplies the initial PiPER gain pair.
        stiffness = {"hip_joint": 40.0, "thigh_joint": 40.0, "calf_joint": 60.0, "piper_joint": 10.0}
        damping = {"hip_joint": 2.0, "thigh_joint": 2.0, "calf_joint": 3.0, "piper_joint": 0.8}
        # Unitree AS2 mjlab simulation limits. Arm torque tuning is separate.
        effort_limits = {"hip_joint": 50.0, "thigh_joint": 50.0, "calf_joint": 75.0}
