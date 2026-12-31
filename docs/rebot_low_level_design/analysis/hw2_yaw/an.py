"""columns: evx, eyaw, vx, yaw, ee, reset, timeout, floor, height, pitch, sat"""
import numpy as np,sys
rng=np.random.default_rng(0)
for f in sys.argv[1:]:
    d=np.load(f); print('==',f.split('/')[-1],'| friction mean per robot %.2f'%d['fric'].mean())
    for n in d.files:
        if n=='fric': continue
        x=d[n]; e=x[:,:,1]; cy=x[:,:,3]-e; cv=x[:,:,2]-x[:,:,0]; T,N=e.shape
        ms=(e**2).mean(0); b=np.sqrt([ms[rng.integers(0,N,N)].mean() for _ in range(500)]).std()
        # time since the command last changed, in steps
        ch=np.vstack([np.ones((1,N),bool),np.abs(np.diff(cy,axis=0))>1e-3]); age=np.zeros((T,N),int)
        for t in range(1,T): age[t]=np.where(ch[t],0,age[t-1]+1)
        late=age>50; r=lambda k:np.sqrt((e[k]**2).mean()) if k.sum()>500 else np.nan
        k=.02; avg=lambda c: c
        w=25; cs=np.cumsum(np.vstack([np.zeros((1,N)),e]),0); a=(cs[w:]-cs[:-w])/w; ok=age[w-1:]>50+w; slow=np.sqrt((a[ok]**2).mean())
        out='%-9s rmse %.3f ±%.3f | late %.3f slow(.5s) %.3f fast %.3f'%(n,np.sqrt((e**2).mean()),b,r(late),slow,np.sqrt(max(r(late)**2-slow**2,0)))
        A=np.abs(cy); bins=[(0,.01),(.01,.25),(.25,.5),(.5,.75),(.75,1.01)]
        out+=' | |cmd| bins '+' '.join('%.3f'%r((A>=lo)&(A<hi)&late) for lo,hi in bins)
        out+=' | resp '+' '.join('%.2f'%((x[:,:,3]*np.sign(cy))[(A>=lo)&(A<hi)&late].mean()/A[(A>=lo)&(A<hi)&late].mean()) for lo,hi in bins[1:])
        fl=x[:,:,7]>0; out+=' | air %.3f floor %.3f'%(r(late&~fl),r(late&fl))
        out+=' | vx cmd <.2,.2-.5,>.5: '+' '.join('%.3f'%r(late&(cv>=lo)&(cv<hi)) for lo,hi in[(-1,.2),(.2,.5),(.5,1)])
        s=np.sign(cy); out+=' | sat %.4f'%x[:,:,10].mean()+' pitch f/a %.1f %.1f h f/a %.3f %.3f'%(57.3*x[:,:,9][fl].mean(),57.3*x[:,:,9][~fl].mean(),x[:,:,8][fl].mean(),x[:,:,8][~fl].mean())
        ns=1-(e[late]**2).mean()/0+0 if 0 else 0
        print(out)
