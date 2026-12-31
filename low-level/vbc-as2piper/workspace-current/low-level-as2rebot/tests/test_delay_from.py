"""Option delay_from: when the one-step action delay starts. Usage: python3 -m tests.test_delay_from"""
from as2rebot.run import make_env
import torch
from as2rebot.configs import configs, options

def main():
    old = {k: v for k, v in options('V').items() if k != 'delay_from'}
    assert configs(options('V'))[0].env.action_delay_warmup_steps == configs(old)[0].env.action_delay_warmup_steps == 240000
    n = 8; cfg, _ = configs(options('V', dict(num_envs=n, delay_from=6000)), 1); assert cfg.env.action_delay_warmup_steps == 144000
    env = make_env(cfg, 1, 'cpu'); env.reset(); torch.manual_seed(0)
    for start, late in ((143990, False), (144010, True)):      # just before and after iteration 6000
        env.global_steps = start; last = None
        for _ in range(4):
            now = torch.rand(n, env.num_actions) - .5; env.step(now.clone())
            want = env._reindex_all(last if late else now) if not late or last is not None else None
            if want is not None: assert torch.allclose(env.actions[:, :12], want[:, :12], atol=1e-6), (start, late)
            last = now
    print('DELAY FROM OK')

if __name__ == '__main__': main()
