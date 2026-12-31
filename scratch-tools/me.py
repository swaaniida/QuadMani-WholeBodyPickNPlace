import wandb
api=wandb.Api(timeout=40)
for r in api.runs('quadruped_capstone/as2rebot-low',filters={'display_name':{'$regex':'mideval_cmp_WG_seed1'}}):
    for x in r.scan_history():
        if x.get('iteration')in(48000,49000,50000):
            print(r.name,x['iteration']); 
            for c in('stand/floor','forward_0.4/air','forward_0.4/floor','backward_0.4/floor','turn_0.6/air','turn_0.6/floor'):
                print('   %-20s'%c,{k:(round(x[c+'/'+k],3) if isinstance(x.get(c+'/'+k),float) else x.get(c+'/'+k)) for k in('fall_pct','vx','yaw','ee_mm','pitch_deg')})
