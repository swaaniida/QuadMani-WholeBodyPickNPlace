import json,numpy as np,warnings; warnings.simplefilter('ignore')
G='CPEG'; nm=dict(C='C',P='C+pitch',E='D+pitch',G='D+pitch+floor')
D={(g,s,i):json.load(open(f'runs/{g}{s}/eval_model_{i}_flat_0kg_delay0.json'))['results'] for g in G for s in (1,2,3) for i in (400,800)}
def num(x): return np.nan if x is None else x
def row(r):
    v=lambda c,k:num(r[c].get(k)); c=lambda q:np.min([num(z) for z in (r[q].get('contact_pct') or [np.nan])])
    W=[x['fall_pct'] for k,x in r.items() if k.endswith('floor')]; A=[x['fall_pct'] for k,x in r.items() if k.endswith('air')]
    return [max(A),max(W),np.mean(W),v('forward_0.4/air','vx'),v('forward_0.4/floor','vx'),v('turn_0.6/air','yaw'),v('forward_0.4/air','ee_mm'),v('stand/floor','ee_mm'),v('forward_0.4/floor','ee_mm'),v('stand/floor','pitch_deg'),v('forward_0.4/floor','pitch_deg'),v('stand/floor','height_m'),c('stand/air'),c('stand/floor')]
H='fallAir fallFl fallFlm vxAir vxFlr yawAir EEair EEstFl EEwkFl pitSt pitWk hStFl minCstA minCstF'.split()
print('iter 800',' '*16,' '.join('%7s'%h for h in H))
for g in G:
    R=[row(D[g,s,800]) for s in (1,2,3)]
    for s,x in enumerate(R): print('   %-14s s%d  '%(nm[g],s+1),' '.join('%7.3g'%z for z in x))
    print('   %-14s MEAN'%nm[g],' '.join('%7.3g'%z for z in np.nanmean(R,0)))
K=['RewardTotal/leg_before_div100','Train/mean_episode_length','Reset/failures_per_1000_env_steps','Tracking/vx_rmse_m_s','Tracking/yaw_rmse_rad_s','EE/position_mean_m','RewardWeighted/leg/base_height','RewardWeighted/leg/pitch_excess','RewardWeighted/leg/stand_feet_lift']
for g in G:
    for s in (1,2,3):
        m=[json.loads(l) for l in open(f'runs/{g}{s}/metrics.jsonl')]
        print(g,s,' '.join('%s=%s'%(q.split('/')[-1][:9],'/'.join('%.3g'%np.mean([x[q] for x in m[a-50:a]]) for a in (400,600,800))) for q in K if q in m[-1]))
