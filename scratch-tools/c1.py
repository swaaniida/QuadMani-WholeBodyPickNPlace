import wandb,numpy as np
A=wandb.Api(timeout=40); R={r.name:r for r in A.runs('quadruped_capstone/as2rebot-low')}; print(sorted(R))
cases=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']
for n in [k for k in R if k.startswith('mideval_cmp_') and '_W_' not in k]:
    for r in [x for x in R[n].scan_history()][-1:]:
        print(n,r.get('iteration'))
        for c in cases:
            for k in ('air','floor'):
                g=lambda q:r.get('%s/%s/%s'%(c,k,q)); f=lambda v:'  -  ' if v is None else '%.3g'%v
                print('  %-13s %-5s fall %s vx %s yaw %s EE %s pitch %s h %s contact %s'%(c,k,f(g('fall_pct')),f(g('vx')),f(g('yaw')),f(g('ee_mm')),f(g('pitch_deg')),f(g('height_m')),[g('contact_'+l) for l in ('FL','FR','RL','RR')]))
h=[x for x in R['cmp_C_seed1'].scan_history()]
K=['Train/mean_episode_length','Reset/failures_per_1000_env_steps','RewardTotal/leg_before_div100','EE/position_mean_m','RewardRaw/leg/collision','RewardRaw/leg/base_height','Tracking/vx_rmse_m_s','Force/support_ratio','Policy/leg_mean_noise_std','RewardRaw/leg/roll']
print('it '+' '.join(k.split('/')[-1][:12].rjust(12) for k in K))
for i in range(0,len(h)-20,100): print('%4d '%i+' '.join('%12.4f'%np.mean([x[k] for x in h[i:i+50] if isinstance(x.get(k),(int,float))]) for k in K))
