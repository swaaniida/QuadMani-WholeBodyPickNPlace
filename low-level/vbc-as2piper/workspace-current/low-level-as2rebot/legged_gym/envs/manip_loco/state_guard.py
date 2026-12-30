"""Take a robot whose simulated state is broken out of training for that step, without touching the others.

NaN never passes a "greater than" test, so the normal termination checks miss it, and one such robot stops the whole
training. A state is broken when a value is not finite or beyond what the robot can physically do (cfg.guard, limits
at least 4 times the largest values seen in healthy training). Finite but impossible speeds matter as much as NaN: they enter the
squared speed penalties and one robot step can outweigh all others.
A broken robot gets its last valid state back before rewards and observations are computed, is reset like a fallen robot, and is
listed in extras['invalid'], where PPO gives its sample zero advantage. Nothing is written while all robots are valid.
"""
import torch

STUCK_STEPS = 10        # broken in this many steps in a row: the reset does not repair it
MAX_EVENTS = 20         # details kept per iteration


class StateGuard:
    def __init__(self, env):
        self.env, self.limit = env, env.cfg.guard
        self.valid = [x.clone() for x in self.buffers()]
        self.invalid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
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
            'body': ~((largest(e.rigid_body_state[..., :7]) <= 1e4) & (largest(e.rigid_body_state[..., 7:10]) <= c.body_lin_vel) & (largest(e.rigid_body_state[..., 10:13]) <= c.body_ang_vel)),
            'force': ~((largest(e.contact_forces) <= c.contact_force) & (largest(e.force_sensor_tensor) <= c.contact_force)),
            'jacobian': ~(largest(e.ee_j_eef) <= 1e3),
        }

    def check(self):
        """Right after the simulation tensors were refreshed."""
        reasons = self.broken()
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
        """The reset refreshes some tensors before the next simulation step, which can bring the broken values back."""
        self.streak = torch.where(self.invalid, self.streak + 1, torch.zeros_like(self.streak))
        if self.invalid.any():
            self.stuck = max(self.stuck, int((self.streak >= STUCK_STEPS).sum()))
            reasons, buffers = self.broken(), self.buffers()
            for now, valid in list(zip(buffers, self.valid))[2:]: now[self.invalid] = valid[self.invalid]      # links, contacts, foot sensors
            again = self.invalid & (reasons['position'] | reasons['orientation'] | reasons['base_speed'])      # the reset pose was not taken over yet
            buffers[0][again] = self.valid[0][again]

    def _record(self, reasons):
        e = self.env; robots = torch.stack(list(reasons.values())).any(0).nonzero(as_tuple=False).flatten().tolist(); self.count += len(robots)
        for name, mask in reasons.items():
            if mask.any(): self.reasons[name] = self.reasons.get(name, 0) + int(mask.sum())
        for i in robots[:max(MAX_EVENTS - len(self.events), 0)]:
            self.events.append(dict(step=int(e.common_step_counter), robot=i, episode_step=int(e.episode_length_buf[i]), reasons=[k for k, v in reasons.items() if v[i]],
                                    root=[float('%.4g' % x) for x in e.root_states[i].tolist()], last_valid_root=[float('%.4g' % x) for x in self.valid[0][i].tolist()]))
