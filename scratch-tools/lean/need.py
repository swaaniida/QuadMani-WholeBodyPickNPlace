import numpy as np,glob,sys
D=sys.argv[1]; R=np.concatenate([np.load(f)['R'] for f in sorted(glob.glob(D+'/p?.npz'))]); g=np.load(D+'/p0.npz')['goals']; P=np.unique(R[:,2]); i,h,p,sh,err,mar,mj2,sv,dev,knee=R[:,:10].T
com,j20,j21=R[:,10],R[:,17],R[:,26]; e0=R[:,15]+R[:,16]; e1=R[:,24]+R[:,25]; lm1=R[:,27]
print('A) smallest lean that reaches with .1 rad joint margin, by body height; straight / 46 deg side')
for z in (.05,.15,.25,.35,.5):
    for H in (.324,.31,.295,.28):
        o=[]
        for y in (0.,.8):
            for x in (.25,.35,.45,.55,.65):
                k=[a for a,q in enumerate(g) if abs(q-[x,y,z]).max()<1e-9]
                if not k: o.append('   - '); continue
                s=(i==k[0])&(abs(h-H)<1e-6)&(err<.01)&(mar>.1)&(knee>.2); o.append('%5.1f'%p[s].min() if s.any() else ' none')
        print('z %.2f h %.3f |'%(z,H),*o[:5],'|',*o[5:])
print('B) z .05, h .324, CoM kept within 40 mm of the feet centre: per pitch')
for x in (.35,.45,.55):
    k=[a for a,q in enumerate(g) if abs(q-[x,0.,.05]).max()<1e-9][0]
    for q in (-5,0,5,10,15,20,25):
        s=np.where((i==k)&(abs(h-.324)<1e-6)&(p==q)&(abs(com)<.04))[0]
        if len(s): a=s[e0[s].argmin()]; print('x %.2f pitch %3d | EE err %3.0f mm margin %5.2f rad | J2 %4.1f / 1kg %4.1f Nm | effort %.3f / 1kg %.3f | peak leg torque 1kg %2.0f%% | shift %+.2f com %+3.0f mm knee margin %.2f'%(x,q,err[a]*1e3,mar[a],j20[a],j21[a],e0[a],e1[a],lm1[a]*100,sh[a],com[a]*1e3,knee[a]))
