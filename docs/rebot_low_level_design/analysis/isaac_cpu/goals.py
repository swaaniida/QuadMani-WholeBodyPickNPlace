"""Compare EE goal samplers for reBot: floor share, IK feasibility over body postures, floor tool pitch."""
import sys; sys.path.insert(0,'/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis')
import val; from val import *
rng=np.random.default_rng(3)
NOSE=(.36,.13,.42)
def sp(n,cz,r,p,yw,ind,do,tag,floor=None,zmin=.02):
    o=[];tot=0
    while len(o)<n:
        R_=rng.uniform(*r); P_=rng.uniform(*np.radians(p)); Y_=rng.uniform(-yw,yw); tot+=1
        if floor and rng.uniform()<floor:   # floor-focused draw inside the SAME sphere: pick z, keep r independent
            z=rng.uniform(.02,.15); s=(z-cz)/R_
            if abs(s)>=np.sin(np.radians(72)): continue
            P_=np.arcsin(s)
        x=.098+R_*np.cos(P_)*np.cos(Y_); y=R_*np.cos(P_)*np.sin(Y_); z=cz+R_*np.sin(P_)
        if z<zmin or (x<NOSE[0] and abs(y)<NOSE[1] and z<.56): continue
        o.append((x,y,z,ind-P_,*(rng.uniform(-1,1,3)*do),tag))
    return o
n=int(sys.argv[1])
D8=np.full(3,.08);D5=np.full(3,.5);D25=np.full(3,.25)
G=[]
G+=sp(n,.4494,(.35,.80),(-72,60),1.2,.38,D8,'A arm-base ctr r.35-.80 d.08')
G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.38,D8,'B arm-base ctr r.35-.70 d.08')
G+=sp(n,.4494,(.35,.65),(-72,60),1.2,.38,D8,'C arm-base ctr r.35-.65 d.08')
G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.38,D25,'D = B with d.25')
G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.38,D5,'E = B with VBC d.50')
G+=sp(n,.5896,(.35,.75),(-72,60),1.2,.38,D8,'F shoulder ctr r.35-.75 d.08')
G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.38,D25,'H = D + 30% floor draw',floor=.3)
G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.38,D8,'I = B + 30% floor draw',floor=.3)
with Pool(14) as P: o=P.map(val.goal,G,chunksize=2)
print('%-34s reach  level-stance | floor share(z<.15) floor reach | floor x range  tool-down at floor'%'sampler')
for t in dict.fromkeys(g[-1] for g in G):
    s=[(g,r) for g,r in zip(G,o) if g[-1]==t]; ok=np.array([r[1]>=0 for g,r in s]); fl=np.array([g[2]<.15 for g,r in s]); X=np.array([g[0] for g,r in s]); dn=np.degrees([g[3] for g,r in s])
    lv=np.array([r[1]==0 for g,r in s])
    print('%-34s %5.1f%%  %5.1f%%      | %5.1f%%  %5.1f%% | %.2f-%.2f  %.0f-%.0f'%(t,100*ok.mean(),100*lv.mean(),100*fl.mean(),100*ok[fl].mean(),*np.percentile(X[fl],[5,95]),*np.percentile(dn[fl],[5,95])))
# original VBC B1Z1 for reference: share of near-floor goals (scaled threshold .15*0.55/.324)
r=np.random.default_rng(0);N=200000; R_=r.uniform(.4,.95,N);P_=r.uniform(-np.pi/2.5,np.pi/3,N);z=.7+R_*np.sin(P_);k=z>0; print('VBC B1Z1 floor share z<.15: %.1f%%, z<.25: %.1f%%'%(100*(z[k]<.15).mean(),100*(z[k]<.25).mean()))
