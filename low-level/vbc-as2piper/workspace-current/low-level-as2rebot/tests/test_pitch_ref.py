"""Option pitch_ref: leaning forward costs least at floor goals and an upright body at high goals. Usage: python3 -m tests.test_pitch_ref"""
from as2rebot.run import make_env
import math, torch
from as2rebot.configs import configs, options

def main():
    n = 8; env = make_env(configs(options('V', dict(num_envs=n, pitch_ref=10., pitch=-3.)))[0], 1, 'cpu')
    assert abs(env.cfg.rewards.pitch_ref - math.radians(10)) < 1e-6 and configs(options('V'))[0].rewards.pitch_ref == 0.
    def cost(degrees, height):
        half = math.radians(degrees) / 2; env.base_quat[:] = torch.tensor([0., math.sin(half), 0., math.cos(half)])
        env.curr_ee_goal_cart_world[:, 2] = env._termination_ground_height() + height
        return math.degrees(float(env.reward_container._reward_pitch_excess()[0][0]))
    for degrees, height, want in ((10, .05, 0), (0, .05, 10), (-20, .05, 30), (0, .6, 0), (0, .9, 0), (-5, .9, 5), (5, .325, 0)): assert abs(cost(degrees, height) - want) < .05, (degrees, height, cost(degrees, height))
    env.cfg.rewards.pitch_ref = 0.; assert abs(cost(-20, .05) - 20) < .05 and abs(cost(20, .05) - 20) < .05
    # Positive pitch must be the direction that lowers the front of the body.
    from isaacgym.torch_utils import quat_apply
    half = math.radians(10) / 2; front = quat_apply(torch.tensor([[0., math.sin(half), 0., math.cos(half)]]), torch.tensor([[1., 0., 0.]])); assert front[0, 2] < 0
    print('PITCH REF OK')

if __name__ == '__main__': main()
