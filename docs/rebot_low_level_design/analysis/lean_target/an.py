import numpy as np,glob,sys
D=sys.argv[1]; R=np.concatenate([np.load(f)['R'] for f in sorted(glob.glob(D+'/p?.npz'))]); g=np.load(D+'/p0.npz')['goals']; P=np.unique(R[:,2])
i,h,p,sh,err,mar,mj2,sv,dev,knee=R[:,:10].T; c0=dict(com=R[:,10],comy=R[:,11],diag=R[:,12],fmin=R[:,13],front=R[:,14],leg=R[:,15],arm=R[:,16],j2=R[:,17],lmax=R[:,18]); c1=dict(com=R[:,19],comy=R[:,20],diag=R[:,21],fmin=R[:,22],front=R[:,23],leg=R[:,24],arm=R[:,25],j2=R[:,26],lmax=R[:,27])
fix=abs(h-.324)<1e-6
def best(mask,cost):
    out=[]
    for k in range(len(g)):
        row=[]
        for q in P:
            s=mask&(i==k)&(p==q); row.append(cost[s].min() if s.any() else np.nan)
        out.append(row)
    return np.array(out)
print('pitch grid',P); 
for name,H in (('height .324',fix),('any height',h>0)):
    ok=H&(err<.01)&(mar>.1)&(knee>.2); eff=c0['leg']+c0['arm']; B=best(ok,eff); 
    print('\n==',name,': pitch range that reaches with 0.1 rad margin | least motor effort pitch, range within 5% | mean over goals')
    for k,(x,y,z) in enumerate(g):
        b=B[k]; v=~np.isnan(b)
        if not v.any(): print('z %.2f x %.2f side %2.0f : none'%(z,x,y*57.3)); continue
        j=np.nanargmin(b); s=ok&(i==k)&(p==P[j]); a=np.where(s)[0][eff[s].argmin()]; w=P[v&(b<=b[j]*1.05)]
        print('z %.2f x %.2f side %2.0f : reach %5.1f..%5.1f | best %5.1f (%5.1f..%5.1f) h %.3f shift %+.2f | effort %.2f (leg %.2f) at 0deg %s | J2 %4.1f Nm, with 1 kg %4.1f | CoM from centre %+3.0f mm, front load %2.0f%%, min foot %2.0f%%'%(z,x,y*57.3,P[v].min(),P[v].max(),P[j],w.min(),w.max(),h[a],sh[a],b[j],c0['leg'][a],'%.2f'%b[list(P).index(0)] if v[list(P).index(0)] else 'no reach',c0['j2'][a],c1['j2'][a],c0['com'][a]*1e3,c0['front'][a]*100,c0['fmin'][a]*100))
