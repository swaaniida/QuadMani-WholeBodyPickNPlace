import json,numpy as np
R={'200N':'low-level-as2piper-head-orin-nocontact/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_200N_0.18m','70N':'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_70N_20261115T133137Z'}
W=[(0,500),(1000,1500),(2500,3000),(4500,5000),(6500,7000),(9500,10000),(12000,12500),(14500,15000),(19500,20000),(27500,28000),(35000,35500),(44500,45000)]
for n,p in R.items():
    rows=[json.loads(l) for l in open(p+'/ablation_metrics.jsonl')]
    ks=[k for k in rows[0] if k.startswith(('Tracking','EE','Reset/failures','Force/norm','RewardWeighted','RewardTotal'))]+['Force/RR_mean_N','Force/FL_mean_N','Force/FR_mean_N','Force/RL_mean_N']
    print('=====',n); print('%-48s'%'iter end',*['%8d'%b for a,b in W])
    for k in ks:
        v=np.array([r.get(k,np.nan) for r in rows],float)
        print('%-48s'%k,*['%8.3f'%np.nanmean(v[a:b]) for a,b in W])
