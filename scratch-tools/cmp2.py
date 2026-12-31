import json,numpy as np,warnings; warnings.simplefilter('ignore')
num=lambda x: np.nan if x is None else x
def row(r):
    r={k:v for k,v in r.items() if not k.startswith('backward')}   # backward is not trained from scratch
    v=lambda c,k:num(r[c].get(k)); c=lambda q:np.min([num(z) for z in (r[q].get('contact_pct') or [np.nan])])
    return [max(x['fall_pct'] for k,x in r.items() if k.endswith(t)) for t in ('air','floor')]+[v('forward_0.4/air','vx'),v('forward_0.4/floor','vx'),v('turn_0.6/air','yaw'),v('forward_0.4/air','ee_mm'),v('stand/floor','ee_mm'),v('forward_0.4/floor','ee_mm'),v('stand/air','pitch_deg'),v('stand/floor','pitch_deg'),v('forward_0.4/floor','pitch_deg'),v('stand/floor','height_m'),c('stand/air'),c('stand/floor')]
H='fallAir fallFl vxAir vxFlr yawAir EEair EEstFl EEwkFl pitAir pitSt pitWk hStFl minCstA minCstF'.split()
print('no backward cases; delay 0'.ljust(32),' '.join('%7s'%h for h in H))
for lab,run,its in (('C','long_C%d',(1200,1600)),('G=D+pitch+floor','long_G%d',(1200,1600)),('C @800','C%d',(800,)),('H=C+floor','H%d',(800,)),('F=D+floor','F%d',(800,)),('G @800','G%d',(800,))):
    for i in its:
        R=[row(json.load(open(f'runs/{run%s}/eval_model_{i}_flat_0kg_delay0.json'))['results']) for s in (1,2,3)]
        for s,x in enumerate(R): print(('%-18s %4d s%d'%(lab,i,s+1)).ljust(32),' '.join('%7.3g'%z for z in x))
        print('   MEAN'.ljust(32),' '.join('%7.3g'%z for z in np.nanmean(R,0)))
print('leg reward / failures per 1000 / pitch cost at 600,800,1200,1600')
for run in ('long_C%d','long_G%d','H%d','F%d'):
    for s in (1,2,3):
        m=[json.loads(l) for l in open(f'runs/{run%s}/metrics.jsonl')]
        print(run%s,len(m),' | '.join(' '.join('%.3g'%np.mean([x.get(k,0) for x in m[a-50:a]]) for a in (600,800,1200,1600) if a<=len(m)) for k in ('RewardTotal/leg_before_div100','Reset/failures_per_1000_env_steps','RewardWeighted/leg/pitch_excess')))
