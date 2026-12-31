import wandb
api=wandb.Api(timeout=40)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    if any(k in r.name for k in ('cmp_V','diag_')): print(r.name,r.state,r.summary.get('_step'),r.summary.get('Posture/pitch_floor_deg'),r.summary.get('Train/mean_episode_length'))
