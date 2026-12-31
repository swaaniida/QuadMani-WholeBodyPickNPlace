import numpy as np, torch, math, os
S=os.path.dirname(os.path.abspath(__file__)); z=np.load(S+'/grid.npz'); H,P=z['H'],np.array(z['P']); ST=.3244069024; p=np.radians(P); E=z['floor_E'].copy(); E[...,2]+=.02; Sh=z['floor_S']
e=np.linalg.norm(E,axis=-1); r=.8*np.exp(-2*np.abs(E).sum(-1)); n=1
print('1) fixed base h .324: pitch, >5cm %, EE reward, arm shortfall'); 
for d in (0,4,6,10,14,16,20): b=list(P).index(d); print('  ',d,round(100*(e[n,b]>.05).mean()),round(r[n,b].mean(),3),round(Sh[n,b].mean(),3))
print('2) leg deviation at h .324 / .285:',{int(d):(round(float(z['D'][1,i]),2),round(float(z['D'][4,i]),2)) for i,d in enumerate(P) if d in(0,10,14,16,20,24)},'max over valid grid',z['D'][z['D']<100].max())
for tag,D in (('planted',z['D']),('free feet',z['Df'])):
  for al in (0,.5,1,2,4):
    for w in (1.,1.5):
        t=r+(w*np.exp(-.05*D)-5*abs(H-ST)[:,None])[...,None]-al*Sh; f=t.reshape(-1,t.shape[-1]); a,b=np.unravel_index(f.argmax(0),t.shape[:2]); g=np.arange(len(a))
        print('3)',tag,'VBC terms + arm_limit',al,'posture',w,'lean %.1f h %.3f, goals leaning >15deg %.0f%%, remaining shortfall %.3f rad'%(P[b].mean(),H[a].mean(),100*(P[b]>15).mean(),Sh[a,b,g].mean()))
# 4) standing gait clock and contact terms, literal formulas
c=torch.distributions.Normal(0,.07).cdf; f=torch.tensor([.5,0.,0.,.5]); d=c(f)*(1-c(f-.5))+c(f-1)*(1-c(f-1.5)); con=torch.ones(4)
vbc=lambda F:-2*(-(1-d)*(1-torch.exp(-F**2/.5))).sum()/4; four=torch.tensor([70.,70,55,55]); three=torch.tensor([90.,60,100,0])
print('4) standing desired contact',d.tolist(),'VBC term, 4 feet / RR lifted',vbc(four).item(),vbc(three).item(),'; current term when standing: 0 / 0')
# 5) sampler shares, VBC box vs reBot boxes, end points + straight path in sphere space
def share(l,cz,boxes,low,thr,n=200000):
    g=torch.Generator().manual_seed(0); u=torch.rand(n,3,generator=g)
    def cart(s): return torch.stack([s[:,0]*s[:,1].cos()*s[:,2].cos(),s[:,0]*s[:,1].cos()*s[:,2].sin(),s[:,0]*s[:,1].sin()],1)
    s=torch.stack([l[0]+(l[1]-l[0])*u[:,0],-math.pi/2.5+(math.pi/3+math.pi/2.5)*u[:,1],-1.2+2.4*u[:,2]],1)
    def bad(s):
        x=cart(s); b=x[:,2]+cz<low
        for lo,hi in boxes: b|=((x>torch.tensor(lo))&(x<torch.tensor(hi))).all(1)
        return b
    keep=s[~bad(s)]; prev=keep[torch.randperm(len(keep),generator=g)]; b=torch.zeros(len(keep),dtype=torch.bool)
    for t in torch.linspace(0,1,10): b|=bad(prev+(keep-prev)*t)
    h=cart(keep[~b])[:,2]+cz; return [round((h<x).double().mean().item(),3) for x in thr]
print('5) floor share: VBC below .234 m (=.15 scaled) and .15 m',share((.4,.95),.7,[([-.8,-.2,-.7],[.1,.2,-.05])],0.,(.234,.15)),' reBot below .15 m',share((.35,.7),.4494,[([-.30,-.112,-.20],[.25,.112,.05]),([-.40,-.25,-.55],[.25,.25,-.2])],.02,(.15,.30)))
# 6) sym vs VBC's own unused l1 term
cmd=torch.tensor([.2,.4,.8,-.4]); v=torch.linspace(-1,1.5,11)
sym=1-(v[:,None]-cmd).abs()/cmd.abs(); l1=(cmd.abs()-(cmd-v[:,None]).abs())/(cmd.abs()+.01); print('6) max |sym - l1|/|sym scale|',((sym*cmd.abs()/(cmd.abs()+.01))-l1).abs().max().item(),'slope per m/s at .2/.8:',2/.2,2/.8)
