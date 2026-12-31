import re
def edit(p,*pairs):
    s=open(p).read()
    for a,b in pairs:
        assert s.count(a)==1,(p,s.count(a),a); s=s.replace(a,b)
    open(p,'w').write(s)
M='legged_gym/envs/manip_loco/manip_loco.py'
edit(M,
("        dof_props_asset['stiffness'][12:18].fill(self.cfg.control.arm_drive_stiffness)\n        dof_props_asset['damping'][12:18].fill(self.cfg.control.arm_drive_damping)\n",
 "        dof_props_asset['stiffness'][12:18] = self.cfg.control.arm_drive_stiffness\n        dof_props_asset['damping'][12:18] = self.cfg.control.arm_drive_damping\n"),
("                                         self.cfg.control.arm_command_velocity_limit)\n            self.gym.set_actor","                                         self.cfg.control.arm_command_velocity_limit, self.cfg.control.arm_drive_scale_damping)\n            self.gym.set_actor"),
("        self.arm_position_targets = arm_pos_targets\n","        self.arm_position_targets = arm_pos_targets\n        if self.arm_gravity: arm_pos_targets = arm_pos_targets + self._arm_gravity_torque() / self.arm_stiffness     # same as a feedforward torque of the drive\n"),
("        self.arm_ik = None\n        if self","        self.arm_ik = None; self.arm_gravity = self.cfg.control.arm_ik == 'gravity'\n        if self"),
("'full': (True, True)}","'full': (True, True), 'gravity': (True, False)}"),
("            self.arm_ik = ArmIK(self.num_envs, self.dof_pos_limits[12:18, 0], self.dof_pos_limits[12:18, 1], self.torque_limits[12:18],\n                                self.cfg.control.arm_drive_stiffness, self.cfg.control.arm_drive_damping,\n",
 "            # The controller knows the gains it sends to the drives, also when they are randomised.\n            nominal = torch.tensor(self.cfg.control.arm_drive_stiffness, dtype=torch.float, device=self.device).expand(6); damping = torch.tensor(self.cfg.control.arm_drive_damping, dtype=torch.float, device=self.device).expand(6)\n            self.arm_stiffness = nominal * self.motor_strength[:, 12:18]; damping = damping * self.motor_strength[:, 12:18] if self.cfg.control.arm_drive_scale_damping else damping\n            limit = self.torque_limits[12:18]\n            if self.arm_gravity: limit = torch.minimum(limit, torch.tensor(self.cfg.control.arm_integral_torque, dtype=torch.float, device=self.device)); self._setup_arm_gravity()\n            self.arm_ik = ArmIK(self.num_envs, self.dof_pos_limits[12:18, 0], self.dof_pos_limits[12:18, 1], limit,\n                                self.arm_stiffness, damping,\n"),
("    def _corrected_ik(self, dpos, drot):\n","""    def _setup_arm_gravity(self):
        # Nominal masses, as in the robot's own model: the random load added to the gripper is not known to the controller.
        names = self.gym.get_actor_rigid_body_names(self.envs[0], self.actor_handles[0]); props = self.gym.get_actor_rigid_body_properties(self.envs[0], self.actor_handles[0])
        self.arm_bodies = [i for i, name in enumerate(names) if name.startswith('rebot_') and name != 'rebot_base_link']
        self.arm_masses = torch.tensor([props[i].mass for i in self.arm_bodies], device=self.device)
        self.arm_masses[self.arm_bodies.index(self.gripper_idx)] -= self.mass_params_tensor[0, 4]

    def _arm_gravity_torque(self):
        n = self.cfg.env.num_gripper_joints                 # vertical speed of each centre of mass per joint speed, times its weight
        return 9.81 * (self.jacobian_whole[:, self.arm_bodies, 2, -(6 + n):-n] * self.arm_masses[None, :, None]).sum(dim=1)

    def _corrected_ik(self, dpos, drot):
"""),
("        torques = torch.cat([default_torques, self.gripper_torques_zero], dim=-1)\n        \n        return torch.clip(torques, -self.torque_limits, self.torque_limits)",
 "        torques = torch.cat([default_torques, self.gripper_torques_zero], dim=-1)\n        torques = torch.clip(torques, -self.torque_limits, self.torque_limits)\n        if self.leg_friction is not None: torques[:, :12] -= self.leg_friction * torch.tanh(self.dof_vel[:, :12] / .1)     # Coulomb friction in the gearbox, after the motor limit\n        return torques"),
("        # Arm policy actions/force commands are masked.","        high = self.cfg.domain_rand.leg_friction_range[1]     # drawn once per joint and robot [Nm]\n        self.leg_friction = torch_rand_float(self.cfg.domain_rand.leg_friction_range[0], high, (self.num_envs, 12), device=self.device) if high > 0 else None\n\n        # Arm policy actions/force commands are masked."),
)
edit('legged_gym/utils/arm_control.py',
("def arm_drive_properties(properties, strength, stiffness, damping, velocity):","def arm_drive_properties(properties, strength, stiffness, damping, velocity, scale_damping=True):"),
("    result['damping'][12:18] = damping * strength\n","    result['damping'][12:18] = damping * strength if scale_damping else damping\n"))
edit('legged_gym/envs/manip_loco/as2_rebot_config.py',
("        gripper_drive_stiffness = 400.","        arm_drive_scale_damping = True          # motor strength scales stiffness and damping together\n        arm_integral_torque = [3., 3., 3., 1., 1., 1.]    # gravity: largest torque the integral may add [Nm]\n        gripper_drive_stiffness = 400."),
("        arm_ik = 'vbc'\n","        # gravity: geometry + gravity torque of the nominal arm + small integral (arm_control.md).\n        arm_ik = 'vbc'\n"),
("        arm_motor_strength_range = [1., 1.]\n","        arm_motor_strength_range = [1., 1.]\n        leg_friction_range = [0., 0.]           # Coulomb friction of each leg joint [Nm], option leg-friction\n"))
edit('as2rebot/configs.py',
("DEFAULTS['pitch_ref'] = 0. ","DEFAULTS['arm_drive'] = 'vbc'   # 'mit': gains the DM motors accept in MIT mode (kd at most 5), stiffness drawn between 1/4 and 1 of 400 / 100 because the final gains need the real arm\nDEFAULTS['wrist_camera'] = 0   # 1: model with the wrist camera and its mount, .102 kg\nDEFAULTS['leg_friction'] = 0.  # largest Coulomb friction of a leg joint [Nm]\nDEFAULTS['pitch_ref'] = 0. "),
("    env.control.arm_ik = str(opt['arm_ik'])\n","""    env.control.arm_ik = str(opt['arm_ik'])
    if opt.get('arm_drive', 'vbc') == 'mit':
        env.control.arm_drive_stiffness = [400.] * 3 + [100.] * 3; env.control.arm_drive_damping = [5.] * 3 + [2.] * 3
        env.control.arm_drive_scale_damping = False; env.domain_rand.arm_motor_strength_range = [.25, 1.]
    elif opt.get('arm_drive', 'vbc') != 'vbc': raise ValueError(opt['arm_drive'])
    if int(opt.get('wrist_camera', 0)): env.asset.file = AS2RebotCfg.asset.file.replace('training.urdf', 'training_camera.urdf')
    env.domain_rand.leg_friction_range = [0., float(opt.get('leg_friction', 0.))]
"""),
("        class control(AS2RebotCfg.control): pass\n","        class control(AS2RebotCfg.control): pass\n        class asset(AS2RebotCfg.asset): pass\n"))
s=open('as2rebot/run.py').read()
assert s.count("    p.add_argument('--lr', type=float")==1
s=s.replace("    p.add_argument('--lr', type=float","    p.add_argument('--arm-drive', choices=['vbc', 'mit'], help='arm motor gains: vbc 400/40, or gains that the DM motors accept'); p.add_argument('--wrist-camera', type=int, choices=[0, 1]); p.add_argument('--leg-friction', type=float, help='largest Coulomb friction of a leg joint [Nm], e.g. 1')\n    p.add_argument('--lr', type=float")
open('as2rebot/run.py','w').write(s)
edit('as2rebot/evaluate.py',
("def setup_differences(manifest, cfg):","""def choose_hardware(args, opt):
    \"\"\"Arm motor gains and wrist camera: an argument wins, then the training run, then the model used before these options existed.\"\"\"
    return tuple((k, getattr(args, k) if getattr(args, k, None) is not None else (opt or {}).get(k, default)) for k, default in (('arm_drive', 'vbc'), ('wrist_camera', 0)))

def setup_differences(manifest, cfg):"""),
("groups.setdefault(arm_ik, []).append(path)","groups.setdefault((arm_ik, choose_hardware(args, opt)), []).append(path)"),
("+ ['--push'] * args.push + ['--checkpoint']","+ ['--push'] * args.push + (['--arm-ik', args.arm_ik] if args.arm_ik else []) + sum([['--' + k.replace('_', '-'), getattr(args, k)] for k in ('arm_drive', 'wrist_camera') if getattr(args, k) is not None], []) + ['--checkpoint']"),
("    arm_mode = next(iter(groups))\n","    arm_mode, hardware = next(iter(groups))\n"),
("terrain=args.eval_terrain, arm_ik=arm_mode)), args.seed)","terrain=args.eval_terrain, arm_ik=arm_mode, **dict(hardware))), args.seed)"),
("arm_ik=arm_mode, arm_ik_source=origin,","arm_ik=arm_mode, arm_ik_source=origin, **dict(hardware),"),
)
s=open('tools/make_urdf.py').read()
a="    tree.write(OUT); print('written'"
assert s.count(a)==1
s=s.replace(a,"""    tree.write(OUT.replace('training', 'training_camera')) if add_camera(robot) else None
    robot.remove(robot[-1]); robot.remove(robot[-1]); tree.write(OUT); print('written'""")
s=s.replace("def main():","""def add_camera(robot, mass=.102, size=(.025, .090, .025), place='-.09 0 .055'):
    \"\"\"Wrist camera with its mount: D435i .072 kg (data sheet) + printed mount .030 kg, on top of the gripper. The mount is not designed yet: mass and place are ASSUMED.\"\"\"
    x, y, z = size; box = ''.join(' i%s%s="%.4g"' % (a, a, mass / 12 * v) for a, v in (('x', y * y + z * z), ('y', x * x + z * z), ('z', x * x + y * y)))
    robot.append(E.fromstring('<link name="rebot_wrist_camera"><inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="%g"/><inertia%s ixy="0" ixz="0" iyz="0"/></inertial>'
        '<collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><box size="%g %g %g"/></geometry></collision></link>' % (mass, box, x, y, z)))
    robot.append(E.fromstring('<joint name="rebot_wrist_camera_joint" type="fixed"><origin xyz="%s" rpy="0 0 0"/><parent link="rebot_end_link"/><child link="rebot_wrist_camera"/></joint>' % place)); return True

def main():""",1)
open('tools/make_urdf.py','w').write(s)
