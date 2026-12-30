"""Take a robot whose simulated state is broken out of training for that step, without touching the others.

NaN never passes a "greater than" test, so the normal termination checks miss it, and one such robot stops the whole
training. A state is broken when a value is not finite or beyond what the robot can physically do (cfg.guard, limits
at least 4 times the largest values seen in healthy training). Finite but impossible speeds matter as much as NaN: they enter the
squared speed penalties and one robot step can outweigh all others.
A broken robot gets its last valid state back before rewards and observations are computed, is reset like a fallen robot, and is
listed in extras['invalid'], where PPO gives its sample zero advantage. Nothing is written while all robots are valid.
Every tensor on its way into the simulator passes write(): a NaN there can crash PhysX, on the GPU together with every other job on it.
"""
import torch

STUCK_STEPS = 10        # broken in this many steps in a row: the reset does not repair it
MAX_EVENTS = 20         # details kept per iteration


class StateGuard:
    def __init__(self, env):
        self.env, self.limit = env, env.cfg.guard
        self.valid = [x.clone() for x in self.buffers()]
        self.previous = [x.clone() for x in self.valid]                 # the same one policy step earlier, for the event details
        self.invalid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.unsafe = {}                              # name -> robots whose value for the simulator had to be replaced since the last check
        self.streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.start_box = env.box_root_state.clone()
        self.clear()

    def clear(self):
        self.count, self.steps, self.stuck, self.reasons, self.events = 0, 0, 0, {}, []

    def buffers(self):
        e = self.env
        return [e.root_states, e.dof_state.view(e.num_envs, -1), e.rigid_body_state, e.contact_forces, e.force_sensor_tensor]

    def broken(self):
        """Reason -> mask. Written as "not within the limit", which NaN and inf also satisfy."""
        e, c = self.env, self.limit
        root, joints = e.root_states, slice(0, e.num_dofs - e.cfg.env.num_gripper_joints)
        beyond = torch.maximum(e.dof_pos - e.dof_pos_limits[:, 1], e.dof_pos_limits[:, 0] - e.dof_pos)
        joint_vel, joint_change = e.dof_vel[:, joints], (e.dof_vel - e.last_dof_vel)[:, joints]
        base_change = root[:, 7:13] - e.last_root_vel
        largest = lambda x: x.abs().flatten(1).amax(1)
        return {
            'position': ~((largest(root[:, :2]) <= 1e4) & ((root[:, 2] - e._termination_ground_height()).abs() <= c.height)),
            'orientation': ~((root[:, 3:7].norm(dim=1) - 1.).abs() <= .1),
            'base_speed': ~((root[:, 7:10].norm(dim=1) <= c.base_lin_vel) & (root[:, 10:13].norm(dim=1) <= c.base_ang_vel)),
            'base_acceleration': ~((base_change[:, :3].norm(dim=1) <= c.base_lin_vel) & (base_change[:, 3:].norm(dim=1) <= c.base_ang_vel)),
            'joint_speed': ~((joint_vel.abs() / e.dof_vel_limits[joints]).amax(1) <= c.joint_vel_ratio),
            'joint_acceleration': ~((joint_change.abs() / e.dof_vel_limits[joints]).amax(1) <= c.joint_vel_ratio),
            'joint_position': ~(beyond.amax(1) <= c.joint_pos_excess),
            'gripper': ~(largest(e.dof_vel[:, joints.stop:]) <= 1e3),
            'link_orientation': ~((e.rigid_body_state[..., 3:7].norm(dim=-1) - 1.).abs() <= .1).all(1),
            'body': ~((largest(e.rigid_body_state[..., :7]) <= 1e4) & (largest(e.rigid_body_state[..., 7:10]) <= c.body_lin_vel) & (largest(e.rigid_body_state[..., 10:13]) <= c.body_ang_vel)),
            'force': ~((largest(e.contact_forces) <= c.contact_force) & (largest(e.force_sensor_tensor) <= c.contact_force)),
            'jacobian': ~(largest(e.ee_j_eef) <= 10.),         # rad per rad and m per rad: about 1
        }

    def write(self, name, x, safe):
        """x (one block of rows per robot), with the rows of a robot replaced by safe if any of its numbers is not finite. No GPU sync."""
        bad = ~torch.isfinite(x.view(self.env.num_envs, -1)).all(1)
        self.unsafe[name] = self.unsafe[name] | bad if name in self.unsafe else bad
        return torch.where(bad.repeat_interleave(x.shape[0] // self.env.num_envs).view(-1, *[1] * (x.dim() - 1)), safe, x)

    def write_state(self):
        """Root (robot and box) and joint state, in place: the reset and the push hand over the tensors of all robots."""
        e = self.env; root, joints = self.start_pose()
        e._root_states[:] = self.write('root', e._root_states, root)
        e.dof_state[:] = self.write('dof', e.dof_state, joints)

    def start_pose(self):
        """Pose after a reset, at rest and without its random part, laid out like _root_states and dof_state."""
        e = self.env; robot = e.base_init_state.repeat(e.num_envs, 1); robot[:, :3] += e.env_origins; robot[:, 7:] = 0.
        joints = torch.stack([e.default_dof_pos, torch.zeros_like(e.default_dof_pos)], dim=1).repeat(e.num_envs, 1)
        return torch.stack([robot, self.start_box], dim=1), joints

    def check(self):
        """Right after the simulation tensors were refreshed."""
        for old, valid in zip(self.previous, self.valid): old.copy_(valid)
        reasons = self.broken(); reasons.update({'write_' + k: v for k, v in self.unsafe.items()}); self.unsafe = {}
        self.invalid = torch.stack(list(reasons.values())).any(0)
        self.steps += 1
        if self.invalid.any():
            self._record(reasons)
            for now, valid in zip(self.buffers(), self.valid): now[self.invalid] = valid[self.invalid]
            self.env.torques[self.invalid] = 0.
            self.env.ee_j_eef[self.invalid] = 0.          # the next arm command then holds the joints
        for now, valid in zip(self.buffers(), self.valid): valid.copy_(now)

    def check_reward(self):
        e = self.env; bad = ~((e.rew_buf.abs() <= self.limit.reward) & (e.arm_rew_buf.abs() <= self.limit.reward))
        if bad.any():
            self._record({'reward': bad & ~self.invalid}); self.invalid = self.invalid | bad
            e.rew_buf[bad] = 0.; e.arm_rew_buf[bad] = 0.
            for sums in (e.episode_sums, e.episode_metric_sums):
                for x in sums.values(): x[bad] = 0.

    def after_reset(self):
        """The reset refreshes some tensors before the next simulation step. For any robot that can bring in broken values the check did not see."""
        self.streak = torch.where(self.invalid, self.streak + 1, torch.zeros_like(self.streak))
        if self.invalid.any(): self.stuck = max(self.stuck, int((self.streak >= STUCK_STEPS).sum()))
        if not self.env.reset_buf.any(): return
        reasons, buffers = self.broken(), self.buffers()
        root = reasons['position'] | reasons['orientation'] | reasons['base_speed']          # for a reset robot: the new pose was not taken over yet
        links = self.invalid | reasons['body'] | reasons['link_orientation']
        if links.any() or root.any():
            again = {'reread_' + k: reasons[k] & ~self.invalid for k in ('position', 'orientation', 'base_speed', 'body', 'link_orientation')}
            if torch.stack(list(again.values())).any(): self._record(again)
            for now, valid in list(zip(buffers, self.valid))[2:]: now[links] = valid[links]     # links, contacts, foot sensors
            buffers[0][root] = self.valid[0][root]

    def _record(self, reasons):
        e = self.env; robots = torch.stack(list(reasons.values())).any(0).nonzero(as_tuple=False).flatten().tolist(); self.count += len(robots)
        for name, mask in reasons.items():
            if mask.any(): self.reasons[name] = self.reasons.get(name, 0) + int(mask.sum())
        for i in robots[:max(MAX_EVENTS - len(self.events), 0)]:
            self.events.append(dict(step=int(e.common_step_counter), robot=i, episode_step=int(e.episode_length_buf[i]), reasons=[k for k, v in reasons.items() if v[i]], **self._details(i)))

    def _details(self, i):
        """State of robot i as it was read, and one policy step earlier (last_valid_*). Joints in the order of joint_names; leg actions too (simulator order)."""
        e = self.env; numbers = lambda x: [float('%.4g' % v) for v in x.tolist()]
        now, old = [[x[i] for x in buffers] for buffers in (self.buffers(), self.previous)]
        def contacts(force):                            # N, every body above 1 N, largest first
            size = dict(zip(e.body_names, numbers(force.norm(dim=-1))))
            return dict(sorted(((k, v) for k, v in size.items() if not v <= 1.), key=lambda x: -x[1] if x[1] == x[1] else -float('inf')))
        push = getattr(e, 'last_push', None)
        return dict(root=numbers(now[0]), last_valid_root=numbers(old[0]), joint_names=list(e.dof_names),
                   joint_pos=numbers(now[1][0::2]), last_valid_joint_pos=numbers(old[1][0::2]), joint_vel=numbers(now[1][1::2]), last_valid_joint_vel=numbers(old[1][1::2]),
                   contact_force=contacts(now[3]), last_valid_contact_force=contacts(old[3]),
                   action=numbers(e.actions[i]), last_action=numbers(e.last_actions[i]), torque=numbers(e.torques[i]),
                   ground_height=float('%.4g' % self._ground(now[0])), last_valid_ground_height=float('%.4g' % self._ground(old[0])),
                   steps_since_push=None if push is None else int(e.common_step_counter) - int(push['step']), push_velocity_change=None if push is None else numbers(push['delta_velocity'][i]))

    def _ground(self, root):
        e = self.env
        if e.cfg.terrain.mesh_type == 'plane': return 0.
        if not torch.isfinite(root[:2]).all(): return float('nan')
        x, y = [int(((root[k] + e.cfg.terrain.border_size) / e.cfg.terrain.horizontal_scale).clamp(0, e.height_samples.shape[k] - 2)) for k in (0, 1)]
        return float(min(e.height_samples[x, y], e.height_samples[x + 1, y], e.height_samples[x, y + 1])) * e.cfg.terrain.vertical_scale
