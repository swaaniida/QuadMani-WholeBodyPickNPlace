import json,glob,sys,numpy as np
d=[json.load(open(f))['results'] for f in sorted(glob.glob(sys.argv[1]+'/s?/eval_%s_*delay1*.json'%sys.argv[2]))]; print(sys.argv[2],'seeds',len(d)); F=[]
for c in d[0]:
    m=lambda k:np.mean([x[c][k] for x in d]); fell=sum(round(x[c]['fall_pct']*.16) for x in d)
    if c.endswith('floor') and 'back' not in c: F.append(m('ee_mm'))
    print('%-19s fell %2d/%d EE %.1f vx %.2f yaw %.2f pitch %.1f'%(c,fell,16*len(d),m('ee_mm'),m('vx'),m('yaw'),m('pitch_deg')),'least contact %d'%np.mean([min(x[c]['contact_pct']) for x in d]) if 'stand' in c else '')
print('floor EE mean of five %.1f'%np.mean(F))
