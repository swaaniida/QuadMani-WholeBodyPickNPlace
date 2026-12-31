import wandb,time
A=wandb.Api(timeout=30)
for r in A.runs('quadruped_capstone/as2rebot-low'):
    if r.name.startswith('mideval') : continue
    s=r.summary; print(r.name,r.state,'iter',s.get('iteration'),'last %.0f min ago'%((time.time()-(s.get('_timestamp') or 0))/60),'created',r.created_at)
    if 'G' in r.name: print('  options',r.config.get('options') or {k:v for k,v in r.config.items() if k in('preset','seed')}); [print('  ',x.get('iteration'),{k.split('/')[-1]:round(x[k],3) for k in ('Force/support_ratio','Train/mean_episode_length','Reset/failures_per_1000_env_steps','RewardTotal/leg_before_div100') if k in x}) for x in list(r.scan_history())[::25][-8:]]
