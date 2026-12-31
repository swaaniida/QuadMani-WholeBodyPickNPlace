"""Still poses by goal height. usage: grid.py out.png  npz=label ... ; stand cases of height.py, time 8.5 s. Green: goal, red: hand."""
import sys,mujoco,numpy as np
from PIL import Image,ImageDraw,ImageFont
V=sys.argv[0].rsplit('/render',1)[0]; out=sys.argv[1]; cols=[a.split('=',1) for a in sys.argv[2:]]; rows=[(0,'goal 5 cm (floor)'),(4,'goal 50 cm'),(6,'goal 90 cm')]
m=mujoco.MjModel.from_xml_path(V+'/robot_lite.xml'); q=mujoco.MjData(m); W_,H_=480,380; r=mujoco.Renderer(m,H_,W_); cam=mujoco.MjvCamera(); cam.elevation=-6; opt=mujoco.MjvOption()
import os
fp=next(p for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',V+'/font.ttf') if os.path.exists(p)); F=ImageFont.truetype(fp,15)
canvas=Image.new('RGB',(W_*len(cols),(H_)*len(rows)+44),(25,32,44)); D0=ImageDraw.Draw(canvas)
for c,(npz,label) in enumerate(cols):
    d=np.load(npz); D0.text((c*W_+10,12),label,font=F,fill='white'); adr=[m.joint(n).qposadr[0] for n in d['dof']]; nd=len(adr)
    for k,(h,name) in enumerate(rows):
        s=d['x'][int(8.5/float(d['dt'])),h*4]; o=d['origin'][h*4]; p=s[:3]-[o[0],o[1],0]; q.qpos[:3]=p; q.qpos[3:7]=s[[6,3,4,5]]; q.qpos[adr]=s[7:7+nd]; mujoco.mj_forward(m,q)
        X,Y,Z,w=s[3:7]; pitch=np.degrees(np.arcsin(2*(w*Y-Z*X))); yaw=np.degrees(np.arctan2(2*(w*Z+X*Y),1-2*(Y*Y+Z*Z)))
        cam.distance=1.75; cam.lookat[:]=[p[0]+.15*np.cos(np.radians(yaw)),p[1]+.15*np.sin(np.radians(yaw)),.38]; cam.azimuth=yaw+90; r.update_scene(q,cam,opt); sc=r.scene
        for pos,col,rad in ((s[7+nd:10+nd],(.1,.75,.2,.9),.03),(s[10+nd:13+nd],(.95,.25,.1,.9),.02)):
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.array([rad]*3,float),np.asarray(pos-[o[0],o[1],0],float),np.eye(3).ravel(),np.array(col,np.float32)); sc.ngeom+=1
        im=Image.fromarray(r.render()); D=ImageDraw.Draw(im); D.rectangle([0,0,W_,28],fill=(25,32,44)); e=np.linalg.norm(s[7+nd:10+nd]-s[10+nd:13+nd])*1000
        D.text((8,4),'%s:  %s %.0f deg, miss %.0f mm'%(name,'FORWARD' if pitch>=0 else 'BACK',abs(pitch),e),font=F,fill=(130,235,150) if pitch>=0 else (255,150,130)); canvas.paste(im,(c*W_,44+k*H_))
canvas.save(out); print('ok',canvas.size)
