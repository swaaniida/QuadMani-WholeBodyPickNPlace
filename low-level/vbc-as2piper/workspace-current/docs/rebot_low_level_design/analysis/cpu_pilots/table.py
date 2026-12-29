import json,sys,numpy as np
print('%-14s %5s | %6s %6s %6s %6s | %7s %7s %7s | %6s | %5s'%('run','fall%','v@.4','v@.8','v@-.4','w@.6','air mm','floor','fl p95','pitchF','RRst'))
for f in sys.argv[1:]:
    r=json.load(open(f))['results']; g=lambda c,k:r[c].get(k,np.nan); C=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']
    m=lambda kind,k:np.mean([g(c+'/'+kind,k) for c in C])
    print('%-14s %5.1f | %6.2f %6.2f %6.2f %6.2f | %7.1f %7.1f %7.1f | %6.1f | %s'%(f.split('/')[-2].replace('piper_',''),np.mean([r[x]['fall_pct'] for x in r]),g('forward_0.4/air','vx'),g('forward_0.8/air','vx'),g('backward_0.4/air','vx'),g('turn_0.6/air','yaw'),m('air','ee_mm'),m('floor','ee_mm'),m('floor','ee_p95_mm'),m('floor','pitch_deg'),[r['stand/'+k]['contact_pct'][3] for k in('air','floor')]))
