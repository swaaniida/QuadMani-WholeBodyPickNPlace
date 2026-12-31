# hardware effect at the same policy, and optimum if the pitch weight changed
import numpy as np; from fit import run
R={k:run(k) for k in ('HH_act_s1','HV_act_s1','VH_act_s1','VV_act_s1','HH_obs_s1','HV_obs_s1','VH_obs_s1','VV_obs_s1','HH_act_s1,HH_act_s2','VV_act_s1,VV_act_s2')}
for m in('act','obs'):
    for p in 'HV':
        a,b=R[p+'H_%s_s1'%m],R[p+'V_%s_s1'%m]; 
        for t in('J','leg/arm_limit'): j=a['n'].index(t); d=a['c'][1,j]-b['c'][1,j]; s=(a['se'][1,j]**2+b['se'][1,j]**2)**.5; print(m,'policy',p,t,'HW2 hw - V4 hw slope %+.4f (%.4f) = %+.1f deg (%.1f)'%(d,s,d/.0209,s/.0209))
for k in ('HH_act_s1,HH_act_s2','VV_act_s1,VV_act_s2'):
    r=R[k]; n=r['n'].index; own=r['M'][r['O']==0,n('pitch')][0]
    for w in (.5,1,2,3):
        f=lambda c:(c[1,n('J')]+(w-1)*c[1,n('leg/pitch_excess')],2*(c[2,n('J')]+(w-1)*c[2,n('leg/pitch_excess')])); s,q=f(r['c']); b=[own-x/y for x,y in map(f,r['bs']) if y<0]; print(k,'pitch weight x%.1f best %.1f [%.1f, %.1f] curvature %.3f'%(w,own-s/q,*np.quantile(b,[.05,.95]),q))
