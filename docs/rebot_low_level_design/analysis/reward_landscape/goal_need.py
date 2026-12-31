"""Share of training goals that need the body: training sampler, level body. Held goals only."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import torch, math
from grid import settle, CZ, STAND
g=torch.Generator().manual_seed(5); T=torch.linspace(0,1,10)[:,None,None]
def cart(s): l,p,y=s[...,0],s[...,1],s[...,2]; return torch.stack([l*p.cos()*y.cos(),l*p.cos()*y.sin(),l*p.sin()],-1)
def draw(n,fl):
    u=torch.rand(n,3,generator=g,dtype=torch.float64); s=torch.stack([.35+.35*u[:,0],-math.pi/2.5+(math.pi/3+math.pi/2.5)*u[:,1],-1.2+2.4*u[:,2]],1)
    f=torch.rand(n,generator=g)<fl; z=.02+.13*u[:,0]; d=CZ-z; rm=torch.clamp(d/math.sin(math.pi/2.5)+1e-4,min=.35); l=rm+(.7-rm)*u[:,1]; s[f,0]=l[f]; s[f,1]=-torch.asin(d/l)[f]; return s,f
def bad(a,b):
    c=cart(torch.lerp(a[None],b[None],T)); c0=c.clone()     # level body: arm-base frame = goal frame
    i=((c>torch.tensor([-.30,-.112,-.20]))&(c<torch.tensor([.25,.112,.05]))).all(-1)|((c>torch.tensor([-.4,-.25,-CZ-.1]))&(c<torch.tensor([.25,.25,-.2]))).all(-1)|(c[...,2]+CZ<.02); return i.any(0)
n=40000; res={}
for fl in (0.,.05,.10,.15,.3):
    cur=torch.tensor([[.5168,.5062,0.]]).expand(n,3).clone().double()
    for rep in range(4):        # chain of goals, as in training
        new=cur.clone(); todo=torch.arange(n); s,f=draw(n,fl)
        for k in range(10):
            b=bad(cur[todo],s[todo]); new[todo[~b]]=s[todo[~b]]; todo=todo[b]
            if not len(todo): break
            r,_=draw(len(todo),0.); r2,_=draw(len(todo),1.); s[todo]=torch.where(f[todo][:,None],r2,r)
        cur=new
    h=CZ+cur[:,0]*cur[:,1].sin(); k=torch.nonzero(h<.35)[:,0]; pick=k[torch.randperm(len(k),generator=g)[:1500]]; out={}
    for nm,hh,th in (('level .324',STAND,0.),('-7deg .28',.28,-7.)):
        _,sh,_=settle(cur[pick],torch.full((len(pick),),hh).double(),torch.full((len(pick),),math.radians(th)).double()); w=len(k)/n
        out[nm]='short>.1 of all %.3f, mean arm cost of all %.4f'%(w*(sh>.1).double().mean(),2*w*sh.mean())
    print('floor',fl,'<.15 %.3f <.20 %.3f'%((h<.15).double().mean(),(h<.20).double().mean()),out,flush=True)
