import numpy as np
r=np.random.default_rng(0); h=np.floor(r.uniform(0,.1,400000)/.005)*.005; h6=np.floor(r.uniform(0,.06,400000)/.005)*.005; m=h6.copy(); m[r.random(len(m))<.4]=0
E=[-.01,.012,.032,.052,.072,.2]
def w(x): return np.histogram(x,E)[0]/len(x)
for ck in ('WG','B0_4000_d0','C_5000_d0'):
    X=np.load(ck+'.npz'); t=np.arange(X['reset'].shape[0])*.02; f=X['reset'][t<9].max(0); ti=X['tile']; b=np.digitize(ti,E)-1; k=X['kind']
    p=X['why_pitch'] if 'why_pitch' in X else None; first=X['reset'][t<9].argmax(0); wp=np.mean([p[first[i],i] for i in np.where(f>0)[0]]) if f.sum() else 0
    q=np.array([f[b==j].mean() for j in range(5)]); print('%-11s ended in 9 s by bump <=1, 1-3, 3-5, 5-7, >7 cm:'%ck,np.round(100*q),'n',np.bincount(b,minlength=5),'| expected on rough 0-10: %.0f%%, 0-6: %.0f%%, mixed: %.0f%%'%tuple(100*(w(x)*q).sum() for x in (h,h6,m)),'| by pitch %.0f%%'%(100*wp))
