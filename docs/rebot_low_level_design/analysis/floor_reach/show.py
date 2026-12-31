import numpy as np,sys,glob
for f in sys.argv[1:]:
    d=np.load(f); n=list(d['names']); c=d['cases']; print(f.split('/')[-1],'fell',d['fell'].sum())
    for v in (0,1):
        for g in range(len(d['zd'])):
            s=(c[:,1]==g)&(c[:,2]==v); q=lambda k:d['x'][s][:,n.index(k)]; print('  %s z%2.0f d%2.0f pitch %5.2f h %.3f ee %5.1f (max %5.1f) orn %4.1f m2 %6.2f req2 %6.2f at %.2f'%('stand' if v==0 else 'walk ',*(100*d['zd'][g]),q('pitch').mean(),q('height').mean(),q('ee').mean(),q('ee').max(),q('orn').mean(),q('m2').mean(),q('req2').mean(),q('at').mean()))
