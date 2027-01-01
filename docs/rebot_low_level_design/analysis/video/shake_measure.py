import numpy as np,sys,glob,os
D=os.path.dirname(os.path.abspath(__file__))+'/'
for f in sys.argv[1:]:
    z=np.load(D+f+'.npz'); x=z['x']; nd=len(z['dof']); dt=float(z['dt']); g=x[...,7+nd:10+nd]; e=x[...,10+nd:13+nd]; t=np.arange(len(x))*dt
    for c,name in ((0,'stand'),(1,'walk')):
        i=slice(4*c,4*c+4); ez=100*(e[:,i,2]-g[:,i,2]); late=(t>8.5); last=(t>10); r=100*np.linalg.norm(e[:,i]-g[:,i],axis=-1); bz=100*x[:,i,2]; p=x[:,i,-1]
        osc=ez[late]; sign=np.diff(np.sign(osc-osc[-50:].mean(0)),axis=0)!=0
        print('%-26s %-5s swing after stop: lowest %+5.2f highest %+5.2f cm | rms 8.5-9.5 s %.2f, 10-11 s %.2f cm | crossings %4.1f | while descending err %.2f | body height swing %.2f cm pitch swing %.2f deg'%(f,name,osc.min(0).mean(),osc.max(0).mean(),np.sqrt((ez[(t>8.5)&(t<9.5)]**2).mean()),ez[last].std(0).mean(),sign.sum(0).mean(),r[(t>6)&(t<8.4)].mean(),(bz[late].max(0)-bz[late].min(0)).mean(),(p[late].max(0)-p[late].min(0)).mean()))
