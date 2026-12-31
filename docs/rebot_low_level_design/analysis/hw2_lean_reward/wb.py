import wandb,numpy as np
api=wandb.Api(timeout=40); K=['RewardTotal/leg_before_div100','RewardTotal/arm_before_div100','Posture/pitch_floor_deg','RewardWeighted/leg/pitch_excess']
for name in('cmp_HW2_seed1','cmp_V4_seed1'):
    r=list(api.runs('quadruped_capstone/as2rebot-low',filters={'display_name':name}))[0]
    for c in(1400,1600,2000,2200,2400,2500,2600):
        h=[x for x in r.scan_history(min_step=c-25,max_step=c+26)]; m=[np.mean([x[k] for x in h if isinstance(x.get(k),(int,float))]) for k in K]; print(name,c,len(h),'leg %.3f arm %.4f leg+.867arm %.3f floor %.1f pitch %.3f'%(m[0],m[1],m[0]+.867*m[1],m[2],m[3]))
