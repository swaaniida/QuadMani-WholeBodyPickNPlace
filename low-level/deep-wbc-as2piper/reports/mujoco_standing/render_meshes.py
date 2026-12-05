from pathlib import Path
import mujoco, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
root=Path.cwd();out=root/'reports/mujoco_standing'
files=[root/'as2piper/legged_gym/resources/robots/widowGo1/urdf/widowGo1.urdf',root/'as2piper/legged_gym/resources/robots/as2piper/urdf/as2piper_center_umi_orin64.urdf']
meshdirs=[out/'meshes_wbc',out/'meshes_as2']
poses=[{**{x+'_thigh_joint':.8 for x in ['FL','FR','RL','RR']},**{x+'_calf_joint':-1.5 for x in ['FL','FR','RL','RR']},'widow_waist':0,'widow_shoulder':0,'widow_elbow':0,'widow_forearm_roll':0,'widow_wrist_angle':0,'widow_wrist_rotate':0}, {**{x+'_thigh_joint':.8 for x in ['FL','FR','RL','RR']},**{x+'_calf_joint':-1.6 for x in ['FL','FR','RL','RR']},'piper_joint1':0,'piper_joint2':.76,'piper_joint3':-.89,'piper_joint4':0,'piper_joint5':.45,'piper_joint6':0,'piper_gripper_joint1':.049,'piper_gripper_joint2':-.049}]
fig=plt.figure(figsize=(14,7))
for panel,(path,meshdir,pose,title) in enumerate(zip(files,meshdirs,poses,['Deep WBC: Go1 + WidowX','AS2 + PiPER + UMI + Orin']),1):
 s=mujoco.MjSpec.from_file(str(path));s.compiler.meshdir=str(meshdir);m=s.compile();d=mujoco.MjData(m)
 for name,val in pose.items():
  jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
  if jid>=0:d.qpos[m.jnt_qposadr[jid]]=val
 mujoco.mj_forward(m,d)
 lows=[]
 for g in range(m.ngeom):
  if not m.geom_contype[g]:continue
  bid=m.geom_bodyid[g];bn=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(bid)) or ''
  if 'foot' in bn.lower() and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE:lows.append(d.geom_xpos[g,2]-m.geom_size[g,0])
 shift=.003-min(lows) if lows else 0.0
 ax=fig.add_subplot(1,2,panel,projection='3d'); count=0
 for g in range(m.ngeom):
  if int(m.geom_type[g])!=int(mujoco.mjtGeom.mjGEOM_MESH):continue
  mid=m.geom_dataid[g];a=m.mesh_vertadr[mid];n=m.mesh_vertnum[mid];fa=m.mesh_faceadr[mid];nf=m.mesh_facenum[mid]
  v=m.mesh_vert[a:a+n].copy();f=m.mesh_face[fa:fa+nf].copy();v=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];v[:,2]+=shift
  if len(f)>2600:f=f[::int(np.ceil(len(f)/2600))]
  ax.add_collection3d(Poly3DCollection(v[f],facecolor='#788a99',edgecolor='none',alpha=.92));count+=1
 for g in range(m.ngeom):
  typ=int(m.geom_type[g]);pos=d.geom_xpos[g].copy();pos[2]+=shift;size=m.geom_size[g]
  if typ==int(mujoco.mjtGeom.mjGEOM_BOX):
   from itertools import product
   vv=np.array(list(product(*[[-size[i],size[i]] for i in range(3)])))@d.geom_xmat[g].reshape(3,3).T+pos
   ff=[[vv[i] for i in face] for face in ((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))]
   ax.add_collection3d(Poly3DCollection(ff,facecolor='#e87532' if 'jetson' in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '') else '#8997a2',edgecolor='#333',alpha=.9))
 ax.set_title(title);ax.set_xlim(-.55,.55);ax.set_ylim(-.42,.42);ax.set_zlim(0,1.0);ax.set_xlabel('forward x (m)');ax.set_ylabel('y (m)');ax.set_zlabel('z (m)');ax.view_init(elev=12,azim=-90);ax.set_box_aspect((1,.8,.8));print(title,'mesh geoms',count,'ground_alignment_m',float(shift))
fig.tight_layout();fig.savefig(out/'standing_comparison.png',dpi=160);print(out/'standing_comparison.png')
