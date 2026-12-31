import numpy as np,glob
D='/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/frm/out/'
for c in (5000,6400,7000,8000):
    F=sorted(glob.glob(D+'t_HW2c_%d_s1?.npz'%c)); X=[]
    for f in F: d=np.load(f); X.append(d['x']); n=list(d['names'])
    x=np.concatenate(X,1); q=lambda k:x[...,n.index(k)]; z=q('gz'); d_=q('gr')*np.cos(q('gp')); fl=z<.2
    per=[ (y[...,n.index('at')][y[...,n.index('gz')]<.2]).mean() for y in X]
    print('== HW2c_%d files %d robots %d resets(fall) %d'%(c,len(F),x.shape[1],((q('reset')>0)).sum()),'floor time %.1f%%'%(100*fl.mean()),'| floor: J2 at limit %.1f%% (per seed %s) req<0 %.1f%% req<5.7 %.1f%% pitch %.2f h %.3f'%(100*q('at')[fl].mean(),np.round(100*np.array(per),1),100*(q('req2')[fl]<0).mean(),100*(q('req2')[fl]<5.73).mean(),q('pitch')[fl].mean(),q('height')[fl].mean()),'| all time: at %.2f%% req<0 %.2f%% req<5.7 %.2f%%'%(100*q('at').mean(),100*(q('req2')<0).mean(),100*(q('req2')<5.73).mean()),'air pitch %.2f h %.3f'%(q('pitch')[~fl].mean(),q('height')[~fl].mean()))
    print('   mean step reward all time: arm_limit %.4f base_height %.4f pitch %.4f'%tuple(q('leg/'+k).mean() for k in ('arm_limit','base_height','pitch_excess')))
    for nm,m in (('stand',np.abs(q('cvx'))+np.abs(q('cyaw'))<.01),('move',np.abs(q('cvx'))+np.abs(q('cyaw'))>=.01)):
        s=fl&m; a=~fl&m; print('   %s: floor time %.1f%% at %.1f%% pitch %.2f h %.3f | air pitch %.2f h %.3f'%(nm,100*s.mean(),100*q('at')[s].mean(),q('pitch')[s].mean(),q('height')[s].mean(),q('pitch')[a].mean(),q('height')[a].mean()))
    for lo,hi in ((0,.4),(.4,.5),(.5,.55),(.55,.7)):
        for zl,zh in ((0,.1),(.1,.2)):
            s=(z>=zl)&(z<zh)&(d_>=lo)&(d_<hi)
            if s.sum()>20: print('   z %.1f-%.1f d %.2f-%.2f time %.2f%% at-limit %3.0f%% req<0 %3.0f%% ee med %.0f mm |yaw| %.2f'%(zl,zh,lo,hi,100*s.mean(),100*q('at')[s].mean(),100*(q('req2')[s]<0).mean(),np.median(q('ee')[s]),np.abs(q('gy')[s]).mean()))
