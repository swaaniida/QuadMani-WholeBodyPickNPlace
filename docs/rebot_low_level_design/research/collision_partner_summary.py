"""Tables of terrain_contact.md section 8. Reads coll/q_ITERATION_sSEED.npz written by collision_partner_probe.py (512 1000 300, seeds 1 and 2)."""
import numpy as np,sys
P={}
for i in (400,1000,1400,1600):
    D=[]
    for s in (1,2):
        try: Z=np.load('coll/q_%d_s%d.npz'%(i,s),allow_pickle=True)
        except Exception: continue
        W=int(Z['W']); st=Z['state'][W:]; cf=Z['cf'][W:]; pen=list(Z['pen']); names=[str(x) for x in Z['names']]; nb=len(names); C=cf[...,pen]>.1; T,N=C.shape[:2]
        S=np.zeros((T,N,len(pen),4),bool)      # ground, arm, box, self
        for r in Z['ev']:
            t,e=int(r[0])-W,int(r[1]); a,b=int(r[2]),int(r[3])
            for x,y in((a,b),(b,a)):
                if 0<=x<nb and x in pen: S[t,e,pen.index(x),0 if y<0 else 2 if y>=nb else 1 if 'rebot' in names[y] else 3]=True
        S&=C[...,None]; w=S/np.maximum(S.sum(-1,keepdims=True),1); D.append((st,C,w))
    P[i]=D
src=['ground','arm','box','self']
print('totals per seed',{i:[round(-10*d[1].sum(-1).mean(),3) for d in P[i]] for i in P})
for i,D in P.items():
    st=np.concatenate([d[0] for d in D],1); C=np.concatenate([d[1] for d in D],1); w=np.concatenate([d[2] for d in D],1); n=C.sum(-1); T,N=n.shape
    se=10*n.mean(0).std()/N**.5; v=-10*w.sum(2).mean((0,1)); sew=10*w.sum(2).mean(0).std(0)/N**.5
    kind=[names[p] for p in pen]; F=[j for j,k in enumerate(kind) if k[0]=='F' and k[1] in 'LR']; R=[j for j,k in enumerate(kind) if k[0]=='R']; B=[kind.index('base_link')]
    print('== V_%d total %.3f +- %.3f | '%(i,-10*n.mean(),se),' '.join('%s %.3f(%.3f)'%(a,b,c) for a,b,c in zip(src,v,sew)),'| ground front %.3f rear %.3f; arm-thigh %.3f arm-body %.3f'%tuple(-10*x for x in (w[:,:,F,0].sum(-1).mean(),w[:,:,R,0].sum(-1).mean(),w[:,:,F,1].sum(-1).mean(),w[:,:,B,1].sum(-1).mean())))
    gh=st[...,7]; pitch=st[...,1]; h=st[...,2]; roll=abs(st[...,0]); g=w[...,0].sum(-1); a=w[...,1].sum(-1); cx=st[...,5]; cw=st[...,6]; stand=(cx==0)&(cw==0)
    for l,m in (('goal<.2',gh<.2),('goal .2-.4',(gh>=.2)&(gh<.4)),('goal>.4',gh>=.4),('stand',stand),('turn',(cx<.2)&~stand),('vx .2-.5',(cx>=.2)&(cx<.5)),('vx>.5',cx>=.5),('nose up >15',pitch<-15),('nose up 5-15',(pitch>=-15)&(pitch<-5)),('level',(abs(pitch)<=5)),('nose down >5',pitch>5),('roll<3',roll<3),('roll 3-8',(roll>=3)&(roll<8)),('roll>8',roll>=8),('h<.26',h<.26),('h .26-.30',(h>=.26)&(h<.3)),('h>.30',h>=.3)):
        print('   %-12s time %.3f coll %6.3f part %.2f ground %.3f arm %.3f | pitch %5.1f roll %4.1f h %.3f'%(l,m.mean(),-10*n[m].mean(),n[m].sum()/n.sum(),-10*g[m].mean(),-10*a[m].mean(),pitch[m].mean(),roll[m].mean(),h[m].mean()))
# how much of the rise in ground contact follows from time spent in other postures (rates of V_400 or V_1000 applied to the later posture mix)
def bins(st): return np.digitize(st[...,1],[-20,-12,-6,0])*100+np.digitize(abs(st[...,0]),[3,7,11])*10+np.digitize(st[...,2],[.25,.28,.31])
B={i:(np.concatenate([bins(d[0]).ravel() for d in D]),np.concatenate([d[2][...,0].sum(-1).ravel() for d in D])) for i,D in P.items()}
for a in (400,1000):
    k,g=B[a]; rate={x:g[k==x].mean() for x in np.unique(k)}
    for b in (1000,1400,1600):
        if b<=a: continue
        kb,gb=B[b]; r=np.array([rate.get(x,np.nan) for x in kb]); m=np.isfinite(r); thin=np.mean([(k==x).sum()<300 for x in kb]) if False else np.isin(kb,[x for x in np.unique(k) if (k==x).sum()<300]).mean()+(~m).mean()
        print('ground V_%d %.3f -> V_%d %.3f; with V_%d rates in the later posture mix %.3f (share of time in postures rare or absent before %.2f)'%(a,-10*g.mean(),b,-10*gb.mean(),a,-10*np.nanmean(r),thin))
