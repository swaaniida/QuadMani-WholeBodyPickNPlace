import numpy as np,glob,sys
D=sys.argv[1]; R=np.concatenate([np.load(f)['R'] for f in sorted(glob.glob(D+'/p?.npz'))]); g=np.load(D+'/p0.npz')['goals']; i,h,p,sh,err,mar,mj2,sv,dev,knee=R[:,:10].T; com=R[:,10]
print('floor goals (5 cm), CoM within 40 mm: smallest-effort option per body height at the smallest lean with .1 rad margin')
for x in (.35,.45,.55):
    k=[a for a,q in enumerate(g) if abs(q-[x,0.,.05]).max()<1e-9][0]
    for H in (.324,.31,.295,.28,.265,.25):
        s=np.where((i==k)&(abs(h-H)<1e-6)&(err<.01)&(mar>.1)&(abs(com)<.04))[0]
        if not len(s): print(x,H,'none'); continue
        s=s[p[s]==p[s].min()]; a=s[R[s,15].argmin()]; print('x %.2f h %.3f | lean %4.1f | leg effort %.3f, with 1 kg %.3f | peak leg torque %2.0f%% | J2 %.1f Nm | knee fold left %.0f deg'%(x,H,p[a],R[a,15],R[a,24],R[a,18]*100,R[a,17],np.degrees(knee[a])))
