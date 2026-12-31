import numpy as np,glob
D='/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/frm/out/'
def cell(d,g,v):
    n=list(d['names']); c=d['cases']; s=(c[:,1]==g)&(c[:,2]==v)&~d['fell']; return {k:d['x'][s][:,n.index(k)].mean() for k in n}
T=['leg/arm_limit','leg/base_height','leg/pitch_excess','arm/tracking_ee_world','leg/stand_still','leg/walking_dof','leg/hip_pos','leg/torques']
print('reward per step (weighted, before /100) at fixed goals, delay 1, 3 seeds, simulator stop unchanged')
for v in (0,1):
  for g,l in ((0,35),(1,45),(3,55)):
    for c in ('HW2c_5000','HW2c_6000','HW2c_6400','HW2c_6800','HW2c_7000','HW2c_7400','HW2c_8000'):
        R=[cell(np.load(f),g,v) for f in sorted(glob.glob(D+'f_%s_s?_d1.npz'%c))]; q=lambda k:np.mean([r[k] for r in R]); tot=np.mean([sum(x for k,x in r.items() if k.startswith('leg/')) for r in R])
        print(('stand','walk')[v],l,c[5:],'pitch %.2f h %.3f'%(q('pitch'),q('height')),*['%s %.3f'%(k.split('/')[1][:12],q(k)) for k in T],'LEG %.3f'%tot)
