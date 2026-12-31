"""PPO must see a time-out flag only on the step where that robot timed out. Run: python3 -m tests.test_timeouts"""
from as2rebot.run import make_env
import torch
from as2rebot.configs import configs, options

cfg, _ = configs(options('B0', dict(num_envs=16)), 1)
env = make_env(cfg, 1, 'cpu'); env.reset()
env.episode_length_buf[:] = torch.randint(0, int(env.max_episode_length), (16,))
real = false = 0
for _ in range(300):
    extras = env.step(torch.zeros(16, 18))[-1]
    if 'time_outs' in extras:
        flags = extras['time_outs'].bool(); real += int((flags & env.time_out_buf.bool()).sum()); false += int((flags & ~env.time_out_buf.bool()).sum())
print('time-outs seen %d, stale flags %d' % (real, false))
assert real > 0 and false == 0, 'stale time-out flags reach PPO'
print('TIMEOUT FLAGS OK')
