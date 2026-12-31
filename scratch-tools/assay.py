import json,glob,numpy as np,sys
R=sys.argv[1]; C=list(range(1050,1601,100)); 
for d in sorted(glob.glob(R+'/as_*')):
    r=[json.loads(l) for l in open(d+'/metrics.jsonl')]; o=[]
    for k in ('Posture/pitch_floor_deg','RewardTotal/leg_before_div100','RewardRaw/leg/roll'):
        o.append(' '.join('%6.2f'%np.nanmean([a.get(k,np.nan) for a in r if abs(a['iteration']-c)<50]) if r[-1]['iteration']>=c-25 else '   -  ' for c in C))
    print('%-11s it %d | floor %s | leg %s | roll %s'%(d.split('as_')[1],r[-1]['iteration'],*o))
