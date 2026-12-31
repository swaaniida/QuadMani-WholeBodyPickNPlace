"""Front-open 3-level shelf reach (near-horizontal tool) and 1 kg gravity torque. Arm+body kinematics, arm-to-shelf contact NOT checked. Read only."""
import val
from val import *
BP=[(.3244,0.),(.3244,np.radians(-10)),(.32,np.radians(8)),(.30,np.radians(10)),(.27,0.),(.24,0.),(.22,0.),(.24,np.radians(12))]
def cell2(a):
    x,z,dn=a; t=np.full(6,np.inf); n=-1
    for i,(h,bp) in enumerate(BP):
        B=Ry(bp); q=ik6(B.T@(np.array([x,0,z])-[0,0,h]),B.T@Ry(np.radians(dn)),SEEDS)
        if q is not None:
            fk(q); g=B.T@np.array([0,0,-9.81]); return x,z,dn,i,np.abs(grav(1.,g))
    return x,z,dn,-1,t
def pay(a):
    r=val.goal(a)
    if r[1]<0: return None
    x,y,z,dn,dr,dp,dy,tag=a; h,bp=BODY[r[1]]; B=Ry(bp); yaw=np.arctan2(y,x-.098)
    q=ik6(B.T@(np.array([x,y,z])-[0,0,h]),B.T@Rz(yaw+dy)@Ry(dn+dp)@Rx(dr),[np.r_[yaw,s[1:]] for s in SEEDS[:3]])
    fk(q); g=B.T@np.array([0,0,-9.81]); return tag,np.hypot(x-.118,y),np.abs(grav(1.,g))
def shelf(n):
    o=[]
    while len(o)<n:
        z=rng.uniform(.25,.95); x=rng.uniform(.60 if z<.35 else .50,.75); y=rng.uniform(-.15,.15)
        dd=rng.uniform(-1,1,3)*np.radians([20,5,15]); o.append((x,y,z,np.radians(rng.uniform(0,20)),*dd,'shelf'))
    return o
if __name__=='__main__':
    xs=np.arange(.40,.86,.05); zs=np.arange(.05,1.11,.1)
    J=[(x,z,dn) for dn in(0,20) for z in zs for x in xs]
    G=sph(200,(.30,.62),(-45,50),1.0,new,np.radians([30,15,15]),'mid')+low(200,'low',np.radians([30,10,15]))+shelf(200)
    with Pool(48) as P: o=P.map(cell2,J,chunksize=4); p=[r for r in P.map(pay,G,chunksize=4) if r]
    for dn in(0,20):
        print('tool-down %d deg: body posture index first solving (0=level stance), J2 Nm @1kg'%dn); print('  z\\x  '+' '.join('%7.2f'%x for x in xs))
        for z in zs: print('  %.2f '%z+' '.join('   -   ' if r[3]<0 else '%d/%4.1f '%(r[3],r[4][1]) for r in o if r[2]==dn and r[1]==z))
    for t in('mid','low','shelf'):
        T=np.array([r[2] for r in p if r[0]==t]); R=np.array([r[1] for r in p if r[0]==t])
        print(t,'solved %d/200'%len(T),'1 kg J2/J3/J4 mean',T.mean(0)[1:4].round(1),'max',T.max(0)[1:4].round(1),'J2>9: %.0f%%'%(100*np.mean(T[:,1]>9)),'J3>9: %.0f%%'%(100*np.mean(T[:,2]>9)),'J4>3: %.0f%%'%(100*np.mean(T[:,3]>3)),'horizontal reach where J2<=9: max %.2f'%R[T[:,1]<=9].max() if (T[:,1]<=9).any() else 'none')
