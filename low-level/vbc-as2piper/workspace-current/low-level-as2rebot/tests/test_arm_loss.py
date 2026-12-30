"""Option arm_loss: 0 removes the gradient of the arm outputs and leaves the leg outputs' gradient as it was. Usage: python3 -m tests.test_arm_loss"""
from as2rebot.run import build_model
import torch
from as2rebot.configs import configs, options
from legged_gym.utils.helpers import class_to_dict
from rsl_rl.algorithms.ppo import PPO

def gradients(arm_loss):
    """Gradients of one update on the same model and the same made-up rollout."""
    torch.manual_seed(0); train = configs(options('V'))[1]; settings = {**class_to_dict(train.algorithm), 'num_learning_epochs': 1, 'num_mini_batches': 1, 'max_grad_norm': 1e9}
    alg = PPO(build_model(train, 'cpu'), device='cpu', **settings); alg.arm_loss = arm_loss; alg.counter = 1500          # mixing ratio 0.5
    alg.init_storage(32, 24, [755], [755], [18])
    arm = {k: torch.zeros(32, 6) for k in ('target_arm_torques', 'current_arm_dof_pos', 'current_arm_dof_vel')}
    for _ in range(24):
        obs = torch.randn(32, 755); action = alg.act(obs, obs)
        alg.process_env_step(action[:, 0], action[:, 1], torch.zeros(32, dtype=torch.bool), arm)
    alg.compute_returns(obs); alg.update()
    return {name: p.grad.clone() if p.grad is not None else torch.zeros_like(p) for name, p in alg.actor_critic.named_parameters()}

def main():
    assert options('V')['arm_loss'] == 1 and options('B0')['arm_loss'] == 1
    on, off = gradients(True), gradients(False)
    leg, arm, trunk = ([n for n in on if n.startswith('actor.') and key in n] for key in ('leg_control_head', 'arm_control_head', 'actor_backbone'))
    assert leg and arm and trunk
    for n in leg: assert torch.allclose(on[n], off[n], atol=1e-7) and on[n].abs().max() > 0, n
    for n in arm: assert (off[n] == 0).all() and on[n].abs().max() > 0, n
    assert torch.allclose(on['std'][..., :12], off['std'][..., :12], atol=1e-7) and (off['std'][..., 12:] == 0).all()
    assert any(not torch.allclose(on[n], off[n], atol=1e-7) for n in trunk)
    for n in on:
        if n.startswith('critic.'): assert torch.allclose(on[n], off[n], atol=1e-7), n
    print('ARM LOSS OK')

if __name__ == '__main__': main()
