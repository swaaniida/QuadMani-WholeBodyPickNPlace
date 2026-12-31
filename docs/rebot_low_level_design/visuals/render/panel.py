"""Render one recorded case. usage: panel.py roll.npz case label out.mp4|out.png [time]. Poses come from the Isaac Gym record; nothing is re-simulated."""
import sys,mujoco,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
npz,case,label,out=sys.argv[1:5]; V=sys.argv[0].rsplit('/render',1)[0]
d=np.load(npz); k=list(d['cases']).index(case); rep=int(d['rep']); f=d['fell'][k*rep:(k+1)*rep]; e=k*rep+(int(np.argmax(f)) if f.any() else 0)
x=d['x'][:,e]; dt=float(d['dt']); o=d['origin'][e]; fallen=x[:,-1]>0; end=int(np.argmax(fallen)) if fallen.any() else len(x)
m=mujoco.MjModel.from_xml_path(V+'/robot_lite.xml'); q=mujoco.MjData(m); adr=[m.joint(n).qposadr[0] for n in d['dof']]; nd=len(adr)
W_,H_=640,480; r=mujoco.Renderer(m,H_,W_); cam=mujoco.MjvCamera(); cam.distance=1.55; cam.elevation=-10; opt=mujoco.MjvOption()
font=ImageFont.truetype(next(p for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',V+'/font.ttf') if __import__('os').path.exists(p)),20)
def quat(a): return a[[3,0,1,2]]
def frame(i):
    s=x[min(i,end-1)]; p=s[:3]-[o[0],o[1],0]; q.qpos[:3]=p; q.qpos[3:7]=quat(s[3:7]); q.qpos[adr]=s[7:7+nd]; mujoco.mj_forward(m,q)
    X,Y,Z,w=s[3:7]; pitch=np.degrees(np.arcsin(np.clip(2*(w*Y-Z*X),-1,1))); yaw=np.degrees(np.arctan2(2*(w*Z+X*Y),1-2*(Y*Y+Z*Z)))
    cam.lookat[:]=[p[0]+.12*np.cos(np.radians(yaw)) if 'turn' not in case else 0,p[1] if 'turn' not in case else 0,.25]; cam.azimuth=(yaw+90) if 'turn' not in case else 90
    if 'turn' in case: cam.elevation=-38; cam.distance=1.75; cam.lookat[:]=[p[0],p[1],.25]
    r.update_scene(q,cam,opt); sc=r.scene
    for pos,rgba,rad in ((s[7+nd:10+nd],(.1,.75,.2,.9),.028),(s[10+nd:13+nd],(.95,.25,.1,.9),.018)):
        g=sc.geoms[sc.ngeom]; mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([rad]*3,float),np.asarray(pos-[o[0],o[1],0],float),np.eye(3).ravel(),np.array(rgba,np.float32)); sc.ngeom+=1
    im=Image.fromarray(r.render()); D=ImageDraw.Draw(im); D.rectangle([0,0,W_,58],fill=(25,32,44)); D.text((10,6),label,font=font,fill='white')
    c=['%s'%n for n,v in zip(('FL','FR','RL','RR'),s[13+nd:17+nd]) if v<2]; t='lean %.0f deg   body %.2f m'%(pitch,p[2])
    if 'stand' in case and i*dt>5: t+='   lifted: '+(','.join(c) or 'none')
    if 'turn' in case: t='commanded 0.6 rad/s   turned %.0f deg in %.1f s'%(np.degrees(np.unwrap(np.arctan2(2*(x[:i+1,6]*x[:i+1,5]+x[:i+1,3]*x[:i+1,4]),1-2*(x[:i+1,4]**2+x[:i+1,5]**2)))[-1]-np.arctan2(2*(x[0,6]*x[0,5]+x[0,3]*x[0,4]),1-2*(x[0,4]**2+x[0,5]**2))),i*dt)
    D.text((10,32),t,font=font,fill=(255,214,102))
    if i>=end: D.rectangle([0,H_-48,W_,H_],fill=(200,30,30)); D.text((W_//2-170,H_-36),'THIS ROBOT FELL at %.1f s'%(end*dt),font=font,fill='white')
    return im
if out.endswith('.png'): frame(int(float(sys.argv[5])/dt)).save(out)
else:
    n=80; import imageio_ffmpeg
    P=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W_,H_),'-r','10','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for j in range(n): P.stdin.write(np.asarray(frame(min(int(j/10/dt),len(x)-1))).tobytes())
    P.stdin.close(); P.wait()
print('ok',out,'fell',f.tolist())
