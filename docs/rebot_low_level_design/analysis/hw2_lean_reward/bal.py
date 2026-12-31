import numpy as np; from fit import run
for k in ('HH_act_s1,HH_act_s2','VV_act_s1,VV_act_s2'):
    r=run(k); n=r['n'].index; own=r['M'][r['O']==0,n('pitch')][0]; rest=['leg/arm_limit','leg/base_height']
    def f(c,pose):
        s=c[1,n('leg/pitch_excess')]+(c[1,n('leg/arm_limit')]+c[1,n('leg/base_height')]+.867*c[1,n('arm/tracking_ee_world')]) if pose else c[1,n('J')]; return own+s/.02094
    for pose in (0,1): print(k,'pose terms' if pose else 'all terms','balance %.1f (%.1f)'%(f(r['c'],pose),np.std([f(x,pose) for x in r['bs']])))
