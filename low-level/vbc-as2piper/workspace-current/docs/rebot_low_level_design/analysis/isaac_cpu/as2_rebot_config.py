"""TEST-ONLY reBot config for CPU checks: VBC defaults unless the hardware forces a change."""
import math
from .as2_head_orin_config import AS2HeadOrinCfg, AS2HeadOrinCfgPPO
KP=[80.,80.,98.4]; KD=[2.941,2.776,2.873]
class AS2RebotCfg(AS2HeadOrinCfg):
    class init_state(AS2HeadOrinCfg.init_state):
        default_joint_angles={**{l+'_'+j+'_joint':a for l in('FL','FR','RL','RR') for j,a in(('hip',0.),('thigh',.8),('calf',-1.6))},
            **{'rebot_joint%d'%i:a for i,a in enumerate([0.,-1.402,-.666,-.642,0.,0.],1)},'rebot_finger_left':.045,'rebot_finger_right':-.045}
    class asset(AS2HeadOrinCfg.asset):
        file='{LEGGED_GYM_ROOT_DIR}/resources/robots/as2rebot/urdf/as2rebot_training.urdf'
        gripper_name='rebot_end_link'; arm_base_offset=[.098,0.,.12501]
        arm_dof_names=['rebot_joint%d'%i for i in range(1,7)]+['rebot_finger_left','rebot_finger_right']
    class control(AS2HeadOrinCfg.control):
        stiffness={**dict(zip(('hip_joint','thigh_joint','calf_joint'),KP)),'rebot':5.}
        damping={**dict(zip(('hip_joint','thigh_joint','calf_joint'),KD)),'rebot':.5}
    class goal_ee(AS2HeadOrinCfg.goal_ee):
        arm_induced_pitch=.6
        collision_lower_limits=[-.30,-.112,-.20]; collision_upper_limits=[.25,.112,.05]
        class sphere_center:
            height_roll_pitch_invariant=True; x_offset=.098; y_offset=0.; z_invariant_offset=.4494
        class ranges(AS2HeadOrinCfg.goal_ee.ranges):
            init_pos_start=[.5168,.5062,0.]; init_pos_end=[.5168,.5062,0.]
            pos_l=[.35,.70]; height_above_ground=[.02,.4494+.7*math.sin(math.pi/3)]
    class rewards(AS2HeadOrinCfg.rewards):
        max_contact_force=150.
class AS2RebotCfgPPO(AS2HeadOrinCfgPPO): pass
