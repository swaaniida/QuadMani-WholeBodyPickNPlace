"""Option yaw_avg: off by default; on equals a hand calculation and starts again after a reset or a new command. Usage: python3 -m tests.test_yaw_avg"""
from as2rebot.run import make_env
import torch
from as2rebot.configs import configs, options

def main():
    n, w = 24, -.5; assert configs(options('V'))[0].rewards.scales.yaw_average == 0.
    old = {k: v for k, v in options('V').items() if k != 'yaw_avg'}; assert configs(old)[0].rewards.scales.yaw_average == 0.     # checkpoints from earlier runs
    try: configs(options('V', dict(yaw_avg=.5)))
    except AssertionError: pass
    else: raise SystemExit('a positive scale would reward the error')
    env = make_env(configs(options('V', dict(num_envs=n, yaw_avg=w)), 1)[0], 1, 'cpu'); env.reset(); torch.manual_seed(5)
    assert env.reward_scales['yaw_average'] == w; seen_now = {}; clear = env.reset_idx
    def reset_idx(ids, start=False):       # called after the reward and before the reset draws new commands
        seen_now.update(command=env.commands[:, :3].clone(), yaw=env.base_ang_vel[:, 2].clone()); clear(ids, start)
    env.reset_idx = reset_idx; env.episode_length_buf[:] = torch.randint(0, int(env.max_episode_length), (n,))
    env.reward_container.reset_yaw_average(torch.arange(n))       # env.reset() already ran one step
    # Random leg actions with the normal command draws, falls and time-outs, against windows kept in plain lists.
    history = [[] for _ in range(n)]; done = [False] * n; command = None; seen = dict(full=0, slid=0, reset=0, command=0)
    for _ in range(400):
        *_, leg, _, now_done, _ = env.step(.7 * torch.randn(n, 18)); rows = env.meter.rewards[-1]
        cost = rows['leg/yaw_average'][0]; others = sum(raw * scale for k, (raw, scale) in rows.items() if k.startswith('leg/') and k != 'leg/yaw_average')
        for i in range(n):
            new_command = command is not None and not torch.equal(command[i], seen_now['command'][i])
            if done[i] or new_command: seen['reset' if done[i] else 'command'] += len(history[i]) >= 25; history[i] = []
            history[i].append(float(seen_now['command'][i, 2]) - float(seen_now['yaw'][i])); full = len(history[i]) >= 25
            want = abs(sum(history[i][-25:]) / 25) if full else 0.
            assert abs(float(cost[i]) - want) < 2e-6 and (full or cost[i] == 0), (i, len(history[i]), float(cost[i]), want)
            assert abs(float(leg[i]) - (float(others[i]) + w * want) / 100) < 1e-6
            seen['full'] += full; seen['slid'] += len(history[i]) > 25
        done, command = now_done.tolist(), seen_now['command']
    assert min(seen.values()) > 10, seen
    # A change of the forward command alone also starts the window again; going to the standing command does too.
    r = env.reward_container; env.commands[:] = .3; r._reward_yaw_average(); env.commands[:] = 0.; env.base_ang_vel[:, 2] = .1
    for i in range(30):
        cost = r._reward_yaw_average()[0]; assert (cost == 0).all() if i < 24 else torch.allclose(cost, torch.full((n,), .1), atol=1e-6), i
    env.commands[0, 0] = .4; cost = r._reward_yaw_average()[0]; assert cost[0] == 0 and (cost[1:] > .09).all()
    r.reset_yaw_average(torch.tensor([2])); env.base_ang_vel[3, 2] = float('nan'); cost = r._reward_yaw_average()[0]; assert cost[2] == 0 and torch.isnan(cost[3])
    r.reset_yaw_average(torch.tensor([3])); env.base_ang_vel[3, 2] = .1       # a value that is not finite leaves with the reset
    for i in range(25): cost = r._reward_yaw_average()[0]; assert torch.isfinite(cost).all()
    assert torch.allclose(cost[3], torch.tensor(.1), atol=1e-6)
    print('YAW AVERAGE OK', seen)

if __name__ == '__main__': main()
