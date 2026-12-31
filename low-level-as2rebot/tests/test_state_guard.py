"""One robot with NaN or an impossible speed is reset and left out; the other robots, the value targets and the weights stay clean.
Runs on the CPU; AS2REBOT_DEVICE=cuda:0 for the GPU. Only what the program reads from the simulator is broken, and every tensor on its way
into the simulator is checked first: a value that is not finite fails the test and is not passed on. AS2REBOT_BREAK_SIMULATOR=1 also writes NaN and 1000 into the simulator
itself: on a GPU that crashed PhysX and with it every other job on the same GPU (2026-12-30). See finite_guard.md."""
import json, os, tempfile, time
from pathlib import Path
import isaacgym
from isaacgym import gymtorch
import torch
from as2rebot.run import make_env
from as2rebot.configs import configs, options
from as2rebot.runner import Runner
from legged_gym.utils.helpers import class_to_dict
import wandb
wandb.init(mode='disabled'); N, BAD, nan, inf = 32, 5, float('nan'), float('inf'); DEVICE = os.environ.get('AS2REBOT_DEVICE', 'cpu'); BREAK = os.environ.get('AS2REBOT_BREAK_SIMULATOR') == '1'; others = torch.arange(N, device=DEVICE) != BAD
if BREAK and DEVICE != 'cpu':
    print('WARNING: AS2REBOT_BREAK_SIMULATOR=1 on %s. This can crash the GPU and kill ALL other jobs on it, also those of other users. Ctrl-C within 10 s to stop.' % DEVICE, flush=True); time.sleep(10)
unwrap, passing = gymtorch.unwrap_tensor, []          # passing: allow values that are not finite
def checked(x):
    assert passing or torch.isfinite(x).all(), 'A value that is not finite was on its way into the simulator'
    return unwrap(x)
gymtorch.unwrap_tensor = checked
cfg, train = configs(options('V', dict(num_envs=N)), 1); env = make_env(cfg, 1, DEVICE); tmp = Path(tempfile.mkdtemp())
runner = Runner(env, class_to_dict(train), log_dir=str(tmp), device=DEVICE); alg, guard = runner.alg, env.guard

class Gym:                                          # changes what the simulator reports, once
    def __init__(self, gym): self.gym, self.change, self.reads, self.nth = gym, None, {}, None
    def __getattr__(self, name): return getattr(self.gym, name)
    def read(self, name, sim):                      # nth = (tensor, n, change): change what the n-th read of a tensor in this step returns
        getattr(self.gym, 'refresh_%s_tensor' % name)(sim); self.reads[name] = self.reads.get(name, 0) + 1
        if self.nth and self.nth[:2] == (name, self.reads[name]): self.nth[2](); self.nth = None
    def refresh_dof_state_tensor(self, sim): self.read('dof_state', sim)
    def refresh_actor_root_state_tensor(self, sim): self.read('actor_root_state', sim)
    def refresh_rigid_body_state_tensor(self, sim): self.read('rigid_body_state', sim)
    def refresh_force_sensor_tensor(self, sim):     # the last state refresh before the check, besides links and Jacobian
        self.gym.refresh_force_sensor_tensor(sim)
    def refresh_jacobian_tensors(self, sim):
        self.gym.refresh_jacobian_tensors(sim)
        if self.change and env.post: self.change(); self.change = None
env.gym = Gym(env.gym); env.post = False
post = env.post_physics_step
def flagged(): env.post = True; post(); env.post = False
env.post_physics_step = flagged

def rollout(steps, at=None, change=None, physics=None, nth=None, reset_other=False):
    """One rollout as in OnPolicyRunner.learn; returns what the bad step looked like."""
    torch.manual_seed(7); obs = env.get_observations(); seen = None
    with torch.inference_mode():
        for i in range(steps):
            if i == at:
                env.gym.change, env.gym.nth, env.gym.reads = change, nth, {}; physics and physics()
                if reset_other: env.episode_length_buf[9] = 10 ** 6
            actions = alg.act(obs, obs, False); obs, _, r, ra, done, info = env.step(actions); alg.process_env_step(r, ra, done, info)
            assert torch.isfinite(obs).all() and torch.isfinite(r + ra).all() and torch.isfinite(env.obs_history_buf).all(), i
            if i == at: seen = done.clone(), info['invalid'].clone(), r.clone()
        alg.compute_returns(obs)
    return seen

def put(tensor, value):
    def change(): tensor[BAD] = value
    return change
cases = dict(
    nan_root=put(env.root_states, nan), nan_velocity=put(env.root_states[:, 7:13], nan), nan_joint=put(env.dof_vel[:, 3:4], nan), nan_link=put(env.rigid_body_state[:, 9], nan),
    inf_force=put(env.contact_forces[:, 0], inf), fast_body=put(env.root_states[:, 7:10], 1000.), spinning=put(env.root_states[:, 10:13], -500.), fast_joint=put(env.dof_vel[:, 4:5], 2000.),
    # The events of the rough-ground run (iterations 504, 228, 550), at the smallest size that explains the logged value loss.
    event_504=put(env.root_states[:, 10:11], 58110.), event_spin=put(env.root_states[:, 11:12], 615.), event_fall=put(env.root_states[:, 9:10], -224.),
    event_joints=put(env.dof_vel[:, :12], 1833.), jump=put(env.root_states[:, 7:8], 25.), all_joints=put(env.dof_vel[:, :12], 300.),
    zero_link=put(env.rigid_body_state[:, env.gripper_idx, 3:7], 0.), large_jacobian=put(env.ee_j_eef, 900.),
    far=put(env.root_states[:, 2:3], 80.), bad_quaternion=put(env.root_states[:, 3:7], 0.), nan_jacobian=put(env.ee_j_eef, nan))
env.reset(); rollout(24); print('OUT no fault: value loss %.3g' % alg.update()[0])
for name, change in cases.items():
    guard.clear(); alg.storage.clear(); done, invalid, _ = rollout(24, 10, change); s = alg.storage
    assert invalid[BAD] and done[BAD] and not invalid[others].any() and guard.count == 1, (name, guard.count, guard.reasons)
    assert torch.allclose(s.returns[10, BAD], s.values[10, BAD]) and torch.isfinite(s.advantages).all(), name     # neither good nor bad news
    assert all(torch.isfinite(x).all() for x in list(env.episode_sums.values()) + [env.last_torques, env.arm_command_filter.last]), name
    loss = alg.update()[0]; assert loss < .3, (name, loss); print('OUT', name, guard.reasons, 'value loss %.3g' % loss)
    if name == 'event_joints': recorded = guard.events[0]
e = recorded; assert len(e['joint_names']) == len(e['joint_pos']) == len(e['last_valid_joint_vel']) == env.num_dofs and e['joint_vel'][:12] == [1833.] * 12 and max(map(abs, e['last_valid_joint_vel'])) < 100
assert len(e['action']) == len(e['last_action']) == 18 and e['action'] != e['last_action'] and set(e['last_valid_contact_force']) <= set(env.body_names) and e['ground_height'] == 0. and json.loads(json.dumps(e)) == e

# Broken reads the check does not see: between two physics steps (4 per policy step), and again after another robot was reset.
reads = {'joint, physics step %d' % n: (('dof_state', n, put(env.dof_vel[:, 3:4], nan)), False, True) for n in (1, 2, 3)}
reads.update({'root after a reset': (('actor_root_state', 2, put(env.root_states, nan)), True, False), 'links after a reset': (('rigid_body_state', 6, put(env.rigid_body_state, nan)), True, False),
              'box': (('actor_root_state', 1, put(env.box_root_state, nan)), True, False)})
for name, (nth, reset_other, out) in reads.items():
    guard.clear(); alg.storage.clear(); done, invalid, _ = rollout(24, 10, nth=nth, reset_other=reset_other)
    assert env.gym.nth is None and guard.count == 1 and {e['robot'] for e in guard.events} == {BAD} and bool(invalid[BAD]) == out and not invalid[others].any(), (name, guard.count, guard.reasons, invalid[BAD])
    loss = alg.update()[0]; assert loss < .3, (name, loss); print('OUT', name, guard.reasons, 'value loss %.3g' % loss)

guard.clear(); alg.storage.clear(); done, invalid, _ = rollout(24, 10, physics=lambda: put(env.arm_command_filter.last, nan)())      # a fault in the program itself
assert guard.count == 1 and invalid[BAD] and not invalid[others].any() and guard.reasons == {'write_arm_target': 1}, guard.reasons
loss = alg.update()[0]; assert loss < .3 and alg.skipped_minibatches == 0, (loss, alg.skipped_minibatches); print('OUT arm target', guard.reasons, 'value loss %.3g' % loss)
root, joints = env._root_states.clone(), env.dof_state.clone()                             # one broken number: the whole robot gets the start pose
env.dof_state[BAD * env.num_dofs + 3, 1] = nan; env.root_states[BAD, 8] = inf; guard.write_state()
now = env.dof_state.view(N, -1, 2); assert torch.equal(now[others], joints.view(N, -1, 2)[others]) and torch.equal(env._root_states[others], root[others])
assert torch.equal(now[BAD, :, 0], env.default_dof_pos) and (now[BAD, :, 1] == 0).all() and torch.isfinite(env._root_states).all()
assert torch.equal(env.root_states[BAD, :3], env.base_init_state[:3] + env.env_origins[BAD]) and list(guard.unsafe) == ['root', 'dof'] and all(x.nonzero().flatten().tolist() == [BAD] for x in guard.unsafe.values())
env._root_states[:], env.dof_state[:], guard.unsafe = root, joints, {}

# The same values written into the simulator itself, so the robot has to recover through the reset. Dangerous on a GPU, see above.
def physics(value):
    def write():
        env.root_states[BAD, 7:13] = value; env.dof_vel[BAD, :12] = value
        env.gym.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states)); env.gym.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state))
    return write
if not BREAK: print('OUT writing broken values into the simulator: skipped (AS2REBOT_BREAK_SIMULATOR=1 turns it on)')
for value in (nan, 1000.) if BREAK else ():
    guard.clear(); alg.storage.clear(); passing.append(1); rollout(24, 5, physics=physics(value)); passing.clear(); print('OUT simulator', value, 'robot steps', guard.count, guard.reasons, 'broken at the end', bool(guard.invalid.any()))
    robots = {e['robot'] for e in guard.events}
    assert BAD in robots, 'The broken robot was not noticed'
    assert robots == {BAD}, 'The fault spread to other robots: %s' % sorted(robots)
    assert guard.count <= 5 and not guard.invalid.any(), 'The reset does not repair the robot (%d broken steps)' % guard.count

# Update: a clean one skips nothing; one sample that is not finite costs its minibatches and never reaches the weights.
weights = lambda: torch.cat([p.detach().flatten().clone() for p in alg.actor_critic.parameters()])
assert alg.skipped_minibatches == 0; alg.minibatches = 0; before = weights(); alg.update(); assert alg.skipped_minibatches == 0 and alg.minibatches == 20 and not torch.equal(before, weights()) and torch.isfinite(weights()).all()
rollout(24); alg.storage.returns[3, 2] = nan; before = weights(); loss = alg.update()
assert alg.skipped_minibatches == 5 and torch.isfinite(weights()).all() and not torch.equal(before, weights()) and all(x == x for x in loss)
rollout(24); alg.storage.observations[3, 2, 70] = inf; alg.update_dagger(); assert torch.isfinite(weights()).all()

# Reports and the stop rule.
guard.clear(); alg.skipped_minibatches = alg.minibatches = 0
def report(count, skipped=0): guard.steps, guard.count, alg.skipped_minibatches, alg.minibatches = 24, count, skipped, 20; return runner.guard_report(1)
assert report(0) == ({'Guard/invalid_robot_steps': 0, 'Guard/invalid_share': 0., 'Guard/stuck_robots': 0, 'Guard/skipped_minibatches': 0}, None)
assert [report(1)[1] is None for _ in range(10)] == [True] * 9 + [False] and report(0)[1] is None and report(1)[1] is None      # 1 of 768 is .13%
assert report(0)[1] is None and report(24 * 2)[1] is not None and report(0)[1] is None
assert [report(0, 10)[1] is None for _ in range(3)] == [True, True, False]
runner.learn(2); rows = [json.loads(x) for x in (tmp / 'metrics.jsonl').read_text().splitlines()]; assert [r['Guard/invalid_share'] for r in rows] == [0., 0.]

# A robot that no reset repairs: training goes on without it, and stops only because 1 of 32 robots is far above the allowed share.
class Stuck(Gym):
    def refresh_jacobian_tensors(self, sim):
        self.gym.refresh_jacobian_tensors(sim)
        env.root_states[BAD] = nan; env.rigid_body_state[BAD] = nan
env.gym = Stuck(env.gym.gym); before = weights()
try: runner.learn(12); stopped = False
except RuntimeError as error: stopped = 'broken simulation state' in str(error)
rows = [json.loads(x) for x in (tmp / 'metrics.jsonl').read_text().splitlines()][2:]
assert stopped and len(rows) == 10 and all(r['Guard/invalid_robot_steps'] == 24 and r['Guard/stuck_robots'] == 1 and r['Guard/skipped_minibatches'] == 0 for r in rows), (stopped, len(rows))
assert torch.isfinite(weights()).all() and not torch.equal(before, weights()) and len((tmp / 'guard.jsonl').read_text().splitlines()) >= 200
print('STATE GUARD OK')
