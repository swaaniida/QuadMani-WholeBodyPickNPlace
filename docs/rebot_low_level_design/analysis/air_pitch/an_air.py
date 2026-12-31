import numpy as np,glob
R=np.concatenate([np.load(f)['R'] for f in sorted(glob.glob('p?.npz'))]); g=np.load('p0.npz')['goals']; P=np.unique(R[:,2]); i,h,p,sh,err,mar,mj2,sv,dev,knee=R[:,:10].T
com,front,leg,arm,j2,lmax,comy=R[:,10],R[:,14],R[:,15],R[:,16],R[:,17],R[:,18],R[:,11]; com1,leg1,arm1,j21,lm1=R[:,19],R[:,24],R[:,25],R[:,26],R[:,27]
print('body .324 m, best fore-aft shift with CoM within 40 mm; per pitch: arm effort | J2 Nm (1 kg) | leg effort | peak leg torque | joint margin deg | manip | EE mm')
for x,y,z in [(.35,0,.5),(.55,0,.5),(.65,0,.5),(.35,0,.7),(.55,0,.7),(.25,0,.9),(.35,0,.9),(.45,0,.9),(.25,0,1.),(.35,0,1.),(.35,.8,.9)]:
    k=[a for a,q in enumerate(g) if abs(q-[x,y,z]).max()<1e-9]
    if not k: print('outside',x,y,z); continue
    print('goal %.2f ahead, %.2f high, side %.0f'%(x,z,y*57.3))
    for q in (-20,-15,-10,-5,0,5,10):
        s=np.where((i==k[0])&(abs(h-.324)<1e-6)&(p==q)&(abs(com)<.04))[0]
        if not len(s): print('   %4d no balanced posture'%q); continue
        a=s[leg[s].argmin()]; c0=np.where((i==k[0])&(abs(h-.324)<1e-6)&(p==q)&(abs(sh)<1e-9))[0]
        print('   %4d  arm %.3f | J2 %4.1f (%4.1f) | leg %.3f | peak %2.0f%% | margin %5.1f | sv %.3f | EE %3.0f | shift %+.2f, CoM without shift %s mm'%(q,arm[a],j2[a],j21[a],leg[a],lmax[a]*100,np.degrees(mar[a]),sv[a],err[a]*1e3,sh[a],'%+.0f'%(com[c0[0]]*1e3) if len(c0) else '-'))
