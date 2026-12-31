import numpy as np,os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'foot_forces'); T=np.array([18,40,60,70,80,100,130,150,200,225])
pen=lambda f,t:np.clip(f-t,0,None).sum(-1).mean()
print('threshold N              ',*['%6d'%t for t in T])
def st(W,cx,lift,xf=.213,xr=-.211,y=.165):
    P=np.array([[xf,y],[xf,-y],[xr,y],[xr,-y]]); A=np.vstack([np.ones(4),P.T]); b=np.array([W,W*cx,0.])
    k=[i for i in range(4) if i!=lift]; f=np.zeros(4); f[k]=np.linalg.lstsq(A[:,k],b,rcond=None)[0]; return f
for nm,W,cx in(('PiPER',229.9,.064),('reBot',259.9,.032),('B1Z1*',569.,.024)):
    kw=dict(xf=.32,xr=-.371,y=.21) if nm=='B1Z1*' else {}
    f4=st(W,cx,None,**kw); f3=st(W,cx,3,**kw); print(nm,'4-foot',f4.round(0),'RR lifted',f3.round(0))
    print('  static gain of planting RR ',*['%6.3f'%(.001*(pen(f3[None],t)-pen(f4[None],t))) for t in T])
for f in('200N45k','70N45k'):
    F=np.load(D+'/%s_plane.npz'%f)['F']
    for k,nm in enumerate(('stand','fwd','turn','back')):
        x=F[:,k*8:(k+1)*8]; print('%-8s %-6s penalty x.001 '%(f,nm),*['%6.3f'%(.001*pen(x,t)) for t in T]); 
        if nm=='fwd':
            print('   share of time active      ',*['%6.2f'%((x>t).any(-1).mean()) for t in T])
            # contrast: same impulse, peaks clipped to 1.2x mid-stance load -> how much would soft landing earn?
            y=x.copy(); on=y>2; cap=150.; ex=np.clip(y-cap,0,None).sum(0,keepdims=True); y=np.minimum(y,cap); room=np.where(on,cap-y,0); y=y+room*(ex/np.maximum(room.sum(0,keepdims=True),1e-6)); print('   gain from softening >150N ',*['%6.3f'%(.001*(pen(x,t)-pen(y,t))) for t in T])
