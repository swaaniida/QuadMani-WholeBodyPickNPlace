"""Arm command-side limits; no claim of an identified motor/firmware model."""
import torch


class ArmCommandFilter:
    """Bound transmitted joint-target slew and optionally model measured delay.

    Velocity limits bound command slew, not guaranteed measured joint velocity.
    No guessed acceleration, continuous torque, or CAN latency is inserted.
    """
    def __init__(self, initial, lower, upper, velocity, dt, delay_steps=0):
        if dt <= 0 or int(delay_steps) != delay_steps or delay_steps < 0:
            raise ValueError('Invalid arm command dt/delay')
        self.lower, self.upper = lower, upper
        self.max_delta = torch.as_tensor(velocity, device=initial.device, dtype=initial.dtype) * dt
        if torch.any(self.max_delta <= 0):
            raise ValueError('Arm command velocity must be positive')
        self.delay_steps = int(delay_steps)
        self.last = initial.clone()
        self.history = initial[:, None, :].repeat(1, self.delay_steps + 1, 1)

    def reset(self, env_ids, position):
        self.last[env_ids] = position
        self.history[env_ids] = position[:, None, :]

    def step(self, desired):
        bounded = torch.maximum(torch.minimum(desired, self.upper), self.lower)
        self.history = torch.cat([self.history[:, 1:], bounded[:, None, :]], dim=1)
        delayed = self.history[:, 0]
        delta = torch.maximum(torch.minimum(delayed - self.last, self.max_delta), -self.max_delta)
        self.last = torch.maximum(torch.minimum(self.last + delta, self.upper), self.lower)
        return self.last.clone()


def shift_jacobian(jacobian, offset):
    """Move the reference point of a world-frame [linear; angular] Jacobian by offset (world frame).

    Isaac Gym returns the Jacobian at the link's centre of mass, while the IK error is measured at
    its origin (the fingertips). VBC's end link has its mass at the origin, so B1Z1 never saw this.
    """
    x, y, z = offset.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).view(-1, 3, 3)
    linear = jacobian[:, :3] - torch.bmm(cross, jacobian[:, 3:])
    return torch.cat([linear, jacobian[:, 3:]], dim=1)


def rotation_vector(half_sine):
    """Axis * sin(angle / 2), as returned by isaacgym.torch_utils.orientation_error, to axis * angle."""
    norm = half_sine.norm(dim=-1, keepdim=True)
    return half_sine * torch.where(norm > 1e-6, 2. * torch.asin(norm.clamp(max=1.)) / norm.clamp(min=1e-6), torch.full_like(norm, 2.))


class ArmIK:
    """Damped least-squares IK step for a position-controlled arm; returns the joint target before slew limiting.

    target = measured joints + correction + integral + feedforward
    * A joint pushed past its limit is held on the limit and the other joints are solved again for the whole error.
    * The integral supplies the constant offset that a position drive needs to carry weight. It is bounded by
      the offset that already gives the joint's maximum torque and it does not grow into a joint limit.
    * twist is the end-effector velocity needed to cancel known body motion; damping / stiffness turns a joint
      velocity into the target offset that makes the drive move at that velocity.
    Uses only joint angles, forward kinematics, the body orientation estimate and the gyro.
    """
    def __init__(self, num_envs, lower, upper, effort, stiffness, damping, integral_gain=0.,
                 ik_damping=.02, rotation_weight=.2):
        self.lower, self.upper = lower, upper
        self.integral_limit = effort / stiffness
        self.lag = damping / stiffness
        self.integral_gain = integral_gain
        self.regular = ik_damping ** 2 * torch.eye(6, device=lower.device)
        self.weight = lower.new_tensor([1.] * 3 + [rotation_weight] * 3)
        self.integral = torch.zeros(num_envs, len(lower), device=lower.device)

    def reset(self, env_ids):
        self.integral[env_ids] = 0.

    def _solve(self, jacobian, error):
        transposed = jacobian.transpose(1, 2)
        return torch.bmm(transposed, torch.linalg.solve(torch.bmm(jacobian, transposed) + self.regular, error.unsqueeze(-1))).squeeze(-1)

    def step(self, position, jacobian, error, twist=None):
        jacobian, error = jacobian * self.weight[:, None], error * self.weight
        held, bound = torch.zeros_like(position, dtype=torch.bool), torch.zeros_like(position)
        for _ in range(4):
            # A held joint does not move, so the free joints take over all of the error and all of the feedforward.
            free = jacobian * (~held).unsqueeze(1)
            motion = self._solve(free, error)
            target = position + self.integral + motion
            if twist is not None:
                target = target + self._solve(free, twist * self.weight) * self.lag
            target = torch.where(held, bound, target)
            high, low = (target > self.upper) & (motion > 0), (target < self.lower) & (motion < 0)
            bound = torch.where(high, self.upper.expand_as(bound), torch.where(low, self.lower.expand_as(bound), bound))
            held = held | high | low
        integral = self.integral + self.integral_gain * motion * (~held)
        self.integral = torch.maximum(torch.minimum(integral, self.integral_limit), -self.integral_limit)
        return torch.maximum(torch.minimum(target, self.upper), self.lower)


def arm_drive_properties(properties, strength, stiffness, damping, velocity, scale_damping=True):
    """Scale effective position-drive response, leaving leg/finger properties alone.

    Gain scaling approximates response variation. Effort saturation is retained;
    this is not an identified torque-constant/current-limit motor model.
    """
    result = properties.copy()
    result['stiffness'][12:18] = stiffness * strength
    result['damping'][12:18] = damping * strength if scale_damping else damping
    result['velocity'][12:18] = velocity
    return result
