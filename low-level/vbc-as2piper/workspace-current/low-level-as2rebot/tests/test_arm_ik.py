"""Corrected arm IK without a simulator: python3 -m tests.test_arm_ik   (planar 6-joint chain, first-order drive with gravity)"""
import importlib.util
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location('arm_control', Path(__file__).resolve().parents[1] / 'legged_gym/utils/arm_control.py')
arm = importlib.util.module_from_spec(spec); spec.loader.exec_module(arm)
torch.manual_seed(0); n = 32; big = torch.full((6,), 10.); effort = torch.tensor([27., 27., 27., 7., 7., 7.])

# 1. Shifted Jacobian equals the Jacobian of the other point of the same rigid body.
twist_jac = torch.randn(n, 6, 6); offset = torch.randn(n, 3); rate = torch.randn(n, 6)
at_com = torch.einsum('nij,nj->ni', twist_jac, rate); shifted = torch.einsum('nij,nj->ni', arm.shift_jacobian(twist_jac, offset), rate)
assert torch.allclose(shifted[:, :3], at_com[:, :3] + torch.cross(at_com[:, 3:], offset, dim=1), atol=1e-4) and torch.equal(shifted[:, 3:], at_com[:, 3:])

# 2. sin(angle / 2) becomes the angle; zero stays finite.
axis = torch.nn.functional.normalize(torch.randn(n, 3), dim=1); angle = torch.linspace(0., 3., n)[:, None]
assert torch.allclose(arm.rotation_vector(axis * torch.sin(angle / 2)), axis * angle, atol=2e-3)

# 3. Away from limits, without integral, one step removes the linearised error.
jacobian = torch.eye(6).repeat(n, 1, 1) + .2 * torch.randn(n, 6, 6); error = .01 * torch.randn(n, 6)
ik = arm.ArmIK(n, -big, big, effort, 400., 40.); target = ik.step(torch.zeros(n, 6), jacobian, error)
assert (torch.einsum('nij,nj->ni', jacobian, target) - error).norm(dim=1).max() < .1 * error.norm(dim=1).max() + 2e-3

# 4. Redundant joint: when joint 0 is on its limit, joint 1 does the work. Solve-then-clamp would lose half.
jacobian = torch.eye(6).repeat(n, 1, 1); jacobian[:, 0, 1] = 1.; jacobian[:, 1, 1] = 0.
upper = big.clone(); upper[0] = 0.; error = torch.zeros(n, 6); error[:, 0] = .1
target = arm.ArmIK(n, -big, upper, effort, 400., 40.).step(torch.zeros(n, 6), jacobian, error)
assert (target[:, 0] <= 0).all() and torch.allclose(target[:, 1], torch.full((n,), .1), atol=1e-3)

# 4b. A joint already on its limit moves no further, whatever its stored integral or its share of the feedforward says.
for stored in (.05, -.05):
    ik = arm.ArmIK(n, -big, upper, effort, 400., 40., .05); ik.integral[:, 0] = stored
    target = ik.step(torch.zeros(n, 6), jacobian, error, error)     # twist .1 needs an extra .1 * 40 / 400 on the free joint
    assert (target[:, 0] <= 0).all() and torch.allclose(target[:, 1], torch.full((n,), .11), atol=1e-3), (stored, target[0])
    assert torch.allclose(ik.integral[:, 0], torch.full((n,), stored)), 'the integral of a held joint must stay'

# 5. First-order drive under a constant load: the plain step keeps load / stiffness, the integral removes it.
def hold(gain, load, goal, steps, ik=None, q=None):
    ik = ik or arm.ArmIK(n, -big / 5, big / 5, effort, 400., 40., gain); q = torch.zeros(n, 6) if q is None else q; peak = 0.
    for _ in range(steps):
        target = ik.step(q, torch.eye(6).repeat(n, 1, 1), goal - q)
        for _ in range(4): q = torch.maximum(torch.minimum(q + .005 * (torch.clamp(400. * (target - q), -effort, effort) - load) / 40., big / 5), -big / 5)
        peak = max(peak, float((q - goal).max()))
    return ik, q, peak
load = effort * .4; goal = torch.full((n, 6), .5)
plain, solved = hold(0., load, goal, 400)[1], hold(.05, load, goal, 400)[1]
assert torch.allclose((goal - plain)[0], load / 400., atol=2e-3) and (goal - solved).abs().max() < 1e-3

# 6. No windup: 20 s against an unreachable goal leaves the integral inside the torque bound and recovery is as clean as a fresh start.
ik, q, _ = hold(.05, load * 0, torch.full((n, 6), 3.), 1000)
assert (ik.integral.abs() <= effort / 400. + 1e-6).all()
for steps in (100, 600):                    # 7 Nm against damping 40 is slow, so the long check is 12 s
    fresh = hold(.05, load * 0, goal, steps, None, q.clone())[1]
    used = arm.ArmIK(n, -big / 5, big / 5, effort, 400., 40., .05); used.integral = ik.integral.clone()
    recovered = hold(.05, load * 0, goal, steps, used, q.clone())[1]
    assert ((recovered - goal).abs().max() - (fresh - goal).abs().max()) < 2e-3, steps
print('recovery error after 12 s [rad]: after windup %.5f, fresh %.5f' % ((recovered - goal).abs().max(), (fresh - goal).abs().max())); assert (recovered - goal).abs().max() < 2e-3
ik.reset(torch.arange(n // 2)); assert (ik.integral[:n // 2] == 0).all()

# 7. Feedforward: a commanded twist turns into the target offset velocity * damping / stiffness.
velocity = torch.zeros(n, 6); velocity[:, 2] = .3
target = arm.ArmIK(n, -big, big, effort, 400., 40.).step(torch.zeros(n, 6), torch.eye(6).repeat(n, 1, 1), torch.zeros(n, 6), velocity)
assert torch.allclose(target[:, 2], torch.full((n,), .03), atol=1e-3)
print('OUT arm IK OK')
