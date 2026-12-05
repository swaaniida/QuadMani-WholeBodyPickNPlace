from pathlib import Path
import os, mujoco
root=Path.cwd(); out=root/'reports/mujoco_standing'
# MuJoCo URDF importer resolves filenames by basename; flatten copied local meshes and point meshdir there.
wbc=root/'as2piper/legged_gym/resources/robots/widowGo1/urdf/widowGo1.urdf'
as2=root/'as2piper/legged_gym/resources/robots/as2piper/urdf/as2piper_center_umi_orin64.urdf'
specs=[]
for p in (wbc,as2):
 s=mujoco.MjSpec.from_file(str(p));s.compiler.meshdir=str(out/'meshes_wbc') if p==wbc else str(out/'meshes_as2')
 try:m=s.compile()
 except Exception as e:
  if p==as2:
   s.compiler.meshdir=str(out/'meshes_as2')
   m=s.compile()
  else:raise
 print(p.name,m.nq,m.nv,m.nbody)
 specs.append((s,m))
import numpy as np
from PIL import Image,ImageDraw
ims=[]
for (spec,m),(label,pose) in zip(specs,[('Deep WBC',{'FL_thigh_joint':.8,'FR_thigh_joint':.8,'RL_thigh_joint':.8,'RR_thigh_joint':.8,'FL_calf_joint':-1.5,'FR_calf_joint':-1.5,'RL_calf_joint':-1.5,'RR_calf_joint':-1.5}),('AS2 + PiPER',{'FL_thigh_joint':.8,'FR_thigh_joint':.8,'RL_thigh_joint':.8,'RR_thigh_joint':.8,'FL_calf_joint':-1.6,'FR_calf_joint':-1.6,'RL_calf_joint':-1.6,'RR_calf_joint':-1.6,'piper_joint1':0,'piper_joint2':.76,'piper_joint3':-.89,'piper_joint4':0,'piper_joint5':.45,'piper_joint6':0,'piper_gripper_joint1':.049,'piper_gripper_joint2':-.049})]):
 d=mujoco.MjData(m)
 for name,val in pose.items():
  jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
  if jid>=0:d.qpos[m.jnt_qposadr[jid]]=val
 # root free joint at qpos 0; ground feet based on current geom bottoms
 mujoco.mj_forward(m,d)
 lows=[]
 for i in range(m.ngeom):
  if m.geom_contype[i] and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_SPHERE and ('foot' in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[i])) or '').lower()): lows.append(d.geom_xpos[i,2]-m.geom_size[i,0])
 if lows:d.qpos[2]+=.003-min(lows)
 mujoco.mj_forward(m,d)
 with mujoco.Renderer(m,height=640,width=640) as r:
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[0,0,.35];cam.distance=1.65;cam.azimuth=135;cam.elevation=-12
  r.update_scene(d,cam); arr=r.render().copy()
 im=Image.fromarray(arr);ImageDraw.Draw(im).text((16,16),label,fill='black',stroke_width=2,stroke_fill='white');ims.append(im)
combined=Image.new('RGB',(1280,640),'white');combined.paste(ims[0],(0,0));combined.paste(ims[1],(640,0));combined.save(out/'standing_comparison.png')
print(out/'standing_comparison.png')
