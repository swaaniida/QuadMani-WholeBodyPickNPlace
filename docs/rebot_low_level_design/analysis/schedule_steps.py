import json,numpy as np
from concurrent.futures import ProcessPoolExecutor
R={'200N':'low-level-as2piper-head-orin-nocontact/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_200N_0.18m','70N':'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_70N_20261115T133137Z'}
K=['Tracking/vx_rmse_m_s','Tracking/yaw_rmse_rad_s','EE/position_mean_m','RewardTotal/leg_before_div100','Reset/failures']
def go(kv):
    n,p=kv;v={k:[] for k in K}
    for i,l in enumerate(open(p+'/ablation_metrics.jsonl')):
        if 4500<=i<13000:
            r=json.loads(l)
            for k in K:v[k].append(r[k])
    o=n
    for a,b in((4600,5000),(5050,5450),(9500,10000),(10010,10100),(10100,10500),(12500,13000)):
        o+='\n  %d-%d '%(a,b)+' '.join('%s=%.3f'%(k.split('/')[1],np.mean(v[k][a-4500:b-4500])) for k in K)
    return o
with ProcessPoolExecutor() as e:print('\n'.join(e.map(go,R.items())))
