import wandb,sys,numpy as np,json
api=wandb.Api(timeout=60); rid=sys.argv[1]; r=api.run('quadruped_capstone/as2piper-low/'+rid)
c=r.config; json.dump(c,open('/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/cfg_%s.json'%rid,'w'),default=str)
h=list(r.scan_history(min_step=0,max_step=6001,page_size=2000)) if len(sys.argv)<3 else []
keys=sorted({k for x in h for k in x}); print(rid,r.name,len(h),'keys',len(keys)); 
want=[k for k in keys if any(t in k.lower() for t in('pitch','yaw','lin_vel','mean_reward','mean_arm_reward','episode_length','base_height','tracking_ee','std','support','fail','terrain'))]
print(want[:60])
def at(k,i):
    v=[x[k] for x in h if x.get(k) is not None and i-40<=x['_step']<=i+40 and isinstance(x[k],(int,float))]; return np.mean(v) if v else float('nan')
for k in want[:34]: print(k[:52].ljust(52),*['%8.3f'%at(k,i) for i in(200,500,1000,2000,3000,5000)])
