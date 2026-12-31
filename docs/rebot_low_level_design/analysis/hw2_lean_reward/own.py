import numpy as np; from nfit import get,mean,se
for g,l in enumerate(('25/35','25/55','5/35','5/55')):
    X={k:get(k,g) for k in ('nHH_act','nVH_own','nH16_own')}; n=X['nHH_act'][0]; show=['pitch','height','J','leg/pitch_excess','leg/base_height','leg/arm_limit','leg/hip_pos','leg/walking_dof','leg/tracking_ang_vel']
    for k in X: print(l,k,' '.join('%s %.3f'%(s[-12:],mean(X[k][2][0.])[n.index(s)]) for s in show),'seJ %.3f'%se(X[k][2][0.])[n.index('J')])
