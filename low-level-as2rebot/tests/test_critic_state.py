"""Option critic_state: extra simulator inputs reach only the value function and start with no effect. Usage: python3 -m tests.test_critic_state [checkpoint without the option]"""
from as2rebot.run import make_env, build_model
import sys, types, torch
from as2rebot.configs import configs, options
from as2rebot.runner import Runner

def main(checkpoint=None):
    n = 16; cfg, train = configs(options('V', dict(num_envs=n, critic_state=1)), 1); _, plain = configs(options('V'), 1)
    env = make_env(cfg, 1, 'cpu'); env.reset()
    for _ in range(40): obs, state, *_ = env.step(torch.zeros(n, env.num_actions))
    assert state.shape == (n, obs.shape[1] + 20) and torch.equal(state[:, :-20], obs) and torch.isfinite(state).all()
    x = state[:, -20:]; ground = env._termination_ground_height()
    assert torch.allclose(x[:, :3] / 2, env.base_lin_vel, atol=.05) and torch.allclose(x[:, 3] / 10 + .324, env.root_states[:, 2] - ground, atol=.005)
    error = env.curr_ee_goal_cart_world - env.ee_pos; alive = env.episode_length_buf > 2
    assert torch.allclose(x[alive, 17:].norm(dim=1) / 10, error.clamp(-.3, .3).norm(dim=1)[alive], atol=.05), 'EE error'
    assert (x[:, 12] >= 0).all() and (x[:, 13] >= x[:, 12] - 1e-5).all() and x.abs().max() < 20, x.abs().max(0)[0]
    # Same weights as without the option, same values until the new weights have learned something.
    torch.manual_seed(1); a = build_model(plain, 'cpu'); torch.manual_seed(1); b = build_model(train, 'cpu')
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()) and set(b.state_dict()) - set(a.state_dict()) == {'critic.state_weight'}
    assert torch.equal(a.evaluate(obs), b.evaluate(state)) and torch.equal(a.act_inference(obs), b.act_inference(obs))
    b.evaluate(state).sum().backward(); assert b.critic.state_weight.grad.abs().sum() > 0
    if checkpoint:
        d = torch.load(checkpoint, map_location='cpu'); old = d['optimizer_state_dict']['state']; a.load_state_dict(d['model_state_dict'])
        exp = {k: old[i]['exp_avg'].clone() for i, (k, _) in enumerate(a.named_parameters()) if i in old}
        alg = types.SimpleNamespace(actor_critic=b, optimizer=torch.optim.Adam(b.parameters())); Runner.add_critic_state(types.SimpleNamespace(alg=alg), d)
        b.load_state_dict(d['model_state_dict'], strict=True); alg.optimizer.load_state_dict(d['optimizer_state_dict'])
        assert torch.equal(a.evaluate(obs), b.evaluate(state)) and len(exp) > 20
        assert all(torch.equal(alg.optimizer.state[p]['exp_avg'], exp[k]) for k, p in b.named_parameters() if k in exp) and not alg.optimizer.state[b.critic.state_weight]
        b.zero_grad(); b.evaluate(state).pow(2).mean().backward(); alg.optimizer.step(); assert b.critic.state_weight.abs().sum() > 0
    print('CRITIC STATE OK')

if __name__ == '__main__': main(*sys.argv[1:])
