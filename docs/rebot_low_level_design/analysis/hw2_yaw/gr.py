"""grid: L columns yaw, vx, ee mm, pitch, height, sat; C columns friction, yaw cmd, vx cmd, goal, rep"""
import numpy as np,sys
for f in sys.argv[1:]:
    d=np.load(f); C=d['C']; print('==',f.split('/')[-1]); names=[n for n in d.files if n!='C' and not n.endswith('_fell')]
    for n in names:
        x=d[n].copy(); fell=d[n+'_fell']; x[:,fell]=np.nan; cy=C[:,1]; e=x[:,:,0]-cy; resp=np.nanmean(x[:,:,0],0)/cy
        w=25; cs=np.cumsum(np.vstack([np.zeros((1,e.shape[1])),e]),0); a=(cs[w:]-cs[:-w])/w
        print(n,'fell %d/%d'%(fell.sum(),len(fell)))
        for v in(0.,.4):
            for y in(.3,.6,1.):
                o=[]
                for fr in(0.,.5,1.):
                    k=(C[:,0]==fr)&(abs(abs(cy)-y)<1e-6)&(C[:,2]==v); air=k&(C[:,3]<4); fl=k&(C[:,3]>=4)
                    o.append('air %.2f fl %.2f rmse %.3f slow %.3f'%(np.nanmean(resp[air])*y,np.nanmean(resp[fl])*y,np.sqrt(np.nanmean(e[:,k]**2)),np.sqrt(np.nanmean(a[:,k]**2))))
                print('  vx %.1f yaw %.1f | '%(v,y)+' | '.join(o))
        wk=(C[:,2]>0)|(abs(cy)>.5)
        for fr in(0.,.5,1.):
            k=wk&(C[:,0]==fr); fl=C[:,3]>=4; print('  fric %.1f rmse %.3f slow %.3f vx@.4 %.3f ee air/fl %.1f %.1f pitch air/fl %.1f %.1f h %.3f %.3f sat %.4f'%(fr,np.sqrt(np.nanmean(e[:,k]**2)),np.sqrt(np.nanmean(a[:,k]**2)),np.nanmean(x[:,k&(C[:,2]>0),1]),np.nanmean(x[:,k&~fl,2]),np.nanmean(x[:,k&fl,2]),np.nanmean(x[:,k&~fl,3]),np.nanmean(x[:,k&fl,3]),np.nanmean(x[:,k&~fl,4]),np.nanmean(x[:,k&fl,4]),np.nanmean(x[:,k,5])))
