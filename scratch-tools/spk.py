import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/'
R=[('B0rough',P+'as2rebot-low/5xnm8sgt'),('P70',P+'as2piper-low/l8onmp0b'),('P200',P+'as2piper-low/gdr8lou4')]+[(r.name,P+'as2rebot-low/'+r.id) for r in api.runs(P+'as2rebot-low') if r.name in('cmp_B0_seed1','cmp_C_seed1','cmp_B0hf10_seed1','cmp_V_seed1','cmp_V2_seed1')]
K=['Loss/value_function','RewardRaw/leg/ang_vel_xy','RewardRaw/leg/dof_acc','RewardRaw/leg/lin_vel_z']
def get(a):
    r=api.run(a[1]); one=lambda k:np.array([[x['_step'],x[k]] for x in r.scan_history(keys=['_step',k],page_size=5000,max_step=5000) if isinstance(x.get(k),(int,float))],float)
    return a[0],{k:one(k) for k in K}
for n,d in ThreadPoolExecutor(7).map(get,R):
    print('==',n)
    for k,v in d.items():
        if not len(v): print('  ',k,'no data'); continue
        y=v[:,1]; med=np.array([np.median(np.abs(y[max(0,i-50):i+51])) for i in range(len(y))]); q=np.abs(y)/(med+1e-12); q[:20]=0; j=np.argsort(-q)[:4]
        print('   %-26s n=%d last=%d  >10x: %d  top: %s'%(k.split('/')[-1],len(y),v[-1,0],(q>10).sum(),'  '.join('it%d %.3g (%.3gx)'%(v[i,0],y[i],q[i]) for i in j)))
