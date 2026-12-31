import json,sys,numpy as np
print('%-10s %5s | %6s %6s | %8s %8s | %7s %7s | %6s %6s | %5s'%('run','iter','fallA%','fallF%','v@.4','v@.8','air mm','floor','pitA','pitF','hF'))
for f in sys.argv[1:]:
    d=json.load(open(f)); r=d['results']; C=['stand','forward_0.4','forward_0.8','turn_0.6','forward_turn']   # backward is untrained before iteration 5000
    m=lambda k,q:np.nanmean([r[c+'/'+k].get(q,np.nan) for c in C]); g=lambda c:r[c].get('vx',np.nan)
    print('%-10s %5d | %6.1f %6.1f | %8.2f %8.2f | %7.1f %7.1f | %6.1f %6.1f | %5.3f'%(f.split('/')[-2].replace('pilot_','s_'),d['iteration'],m('air','fall_pct'),m('floor','fall_pct'),g('forward_0.4/air'),g('forward_0.8/air'),m('air','ee_mm'),m('floor','ee_mm'),m('air','pitch_deg'),m('floor','pitch_deg'),m('floor','height_m')))
