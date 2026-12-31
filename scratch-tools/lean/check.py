import sys,re; sys.argv=['x','/tmp/none.npz','0','1000000']+sys.argv[1:]
src=open(sys.argv[-1]).read(); sys.argv=sys.argv[:-1]; src=src[:src.index('part,n=')]; exec(src)
import numpy as np
for h,p in ((.324,0.),(.324,10.),(.295,15.),(.28,-10.)):
    th=math.radians(p); ew,sh,q=G.settle(sph,torch.full((len(goals),),h),torch.full((len(goals),),th)); e=[];ft=[]
    l=leg(h,th,.02)
    for i,(x,y,z) in enumerate(goals):
        d.qpos[:]=0; d.qpos[:3]=(0,0,h); d.qpos[3:7]=(math.cos(th/2),0,math.sin(th/2),0); d.qpos[qa]=[0,*l[0]]*2+[0,*l[1]]*2+q[i].tolist(); mujoco.mj_forward(m,d)
        gw=np.array([.098+x*math.cos(y),x*math.sin(y),z]); e.append(abs(np.linalg.norm(gw-d.xpos[ee])-ew[i].norm().item()))
    print(h,p,'mujoco hand vs own FK, max mm %.3f'%(1e3*max(e)),'feet z',np.round(d.xpos[feet][:,2],4),'feet x',np.round(d.xpos[feet][:,0],3),'mass %.2f'%M)
