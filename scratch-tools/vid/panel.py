"""One policy, goal moving from 90 cm to the floor. usage: panel.py roll.npz case(0 stand,1 walk) title out.mp4. Poses come from the Isaac Gym record, nothing is re-simulated."""
import sys,mujoco,numpy as np,subprocess,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
npz,case,title,out=sys.argv[1:5]; V=sys.argv[5]; d=np.load(npz); e=int(case)*4; x=d['x'][:,e]; o=d['origin'][e]; dt=float(d['dt']); H=d['h']
m=mujoco.MjModel.from_xml_path(V+'/robot_lite.xml'); q=mujoco.MjData(m); adr=[m.joint(n).qposadr[0] for n in d['dof']]; nd=len(adr)
W_,H_=640,480; r=mujoco.Renderer(m,H_,W_); cam=mujoco.MjvCamera(); cam.elevation=-6; cam.distance=1.7; opt=mujoco.MjvOption()
F=lambda s: ImageFont.truetype(sys.argv[0].rsplit('/',1)[0]+'/kr.ttf',s); f1,f2,f3=F(24),F(22),F(34); dark=(25,32,44); G,R_,Y=(130,235,150),(255,150,130),(255,214,102)
def frame(i):
    s=x[i]; p=s[:3]-[o[0],o[1],0]; q.qpos[:3]=p; q.qpos[3:7]=s[[6,3,4,5]]; q.qpos[adr]=s[7:7+nd]; mujoco.mj_forward(m,q)
    X,Yq,Z,w=s[3:7]; yaw=np.degrees(np.arctan2(2*(w*Z+X*Yq),1-2*(Yq*Yq+Z*Z))); c,sn=np.cos(np.radians(yaw)),np.sin(np.radians(yaw)); pit=x[max(0,i-12):i+13,-1].mean()
    cam.lookat[:]=[p[0]+.15*c,p[1]+.15*sn,.42]; cam.azimuth=yaw+90; r.update_scene(q,cam,opt); sc=r.scene
    for pos,col,rad in ((s[7+nd:10+nd],(.1,.75,.2,.9),.032),(s[10+nd:13+nd],(.95,.25,.1,.9),.02)):
        mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.array([rad]*3,float),np.asarray(pos-[o[0],o[1],0],float),np.eye(3).ravel(),np.array(col,np.float32)); sc.ngeom+=1
    im=Image.fromarray(r.render()); D=ImageDraw.Draw(im); D.rectangle([0,0,W_,44],fill=dark); D.text((14,6),title,font=f1,fill='white')
    D.rectangle([0,H_-62,W_,H_],fill=dark); t='앞으로 %.0f°'%pit if pit>=.5 else '뒤로 %.0f°'%-pit if pit<=-.5 else '수평'
    D.text((14,H_-54),t,font=f3,fill=G if pit>=.5 else R_ if (H[i]<.3 and pit<=-.5) else 'white'); err=np.linalg.norm(x[max(0,i-12):i+13,7+nd:10+nd]-x[max(0,i-12):i+13,10+nd:13+nd],axis=-1).mean()*1000
    if i*dt>3: D.text((215,H_-45),'목표 높이 %.0f cm    손끝 오차 %.0f mm'%(H[i]*100,err),font=f2,fill=Y)
    return im
if out.endswith('.png'): frame(int(float(sys.argv[6])/dt)).save(out)
else:
    P=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W_,H_),'-r','12','-i','-','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for t in np.arange(2.5,10.95,1/12): P.stdin.write(np.asarray(frame(int(t/dt))).tobytes())
    P.stdin.close(); P.wait()
k=[int(t/dt) for t in (3.2,6.2,10.5)]; print(npz.split('/')[-1],'stand' if case=='0' else 'walk','fell',d['fell'].tolist(),*['| goal %.2f m pitch %.1f'%(H[j],x[j-25:j+25,-1].mean()) for j in k])
