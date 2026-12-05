"""CPU XML/FK/triangle-surface checks and collision-geometry preview, not simulation."""
import hashlib
import json
import math
import struct
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'as2piper/legged_gym/resources/robots/as2piper/urdf'
BASE = DIR / 'as2piper_center_umi.urdf'
OUT = DIR / 'as2piper_center_umi_orin64.urdf'

def xyz(text):
    return np.array([float(v) for v in text.split()])

def origin(element):
    t = np.eye(4)
    if element is None:
        return t
    x,y,z = xyz(element.get('rpy','0 0 0'))
    cx,sx,cy,sy,cz,sz = math.cos(x),math.sin(x),math.cos(y),math.sin(y),math.cos(z),math.sin(z)
    t[:3,:3] = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @ np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @ np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    t[:3,3] = xyz(element.get('xyz','0 0 0'))
    return t

def triangles(path):
    b = path.read_bytes()
    n = struct.unpack_from('<I',b,80)[0] if len(b)>=84 else 0
    if len(b)==84+50*n:
        return np.array([struct.unpack_from('<12f',b,84+50*i)[3:] for i in range(n)]).reshape(-1,3,3)
    v=[list(map(float,line.split()[1:])) for line in b.decode().splitlines() if line.strip().startswith('vertex ')]
    return np.array(v).reshape(-1,3,3)

def surface_hits(t, center, half):
    # Separating-axis triangle vs axis-aligned box; touching counts as overlap.
    v=t-center
    edges=np.roll(v,-1,axis=1)-v
    axes=[np.broadcast_to(a,(len(t),3)) for a in np.eye(3)]
    axes.append(np.cross(edges[:,0],edges[:,1]))
    axes.extend(np.cross(edges[:,i],a) for i in range(3) for a in np.eye(3))
    hit=np.ones(len(t),dtype=bool)
    for a in axes:
        projection=np.einsum('nij,nj->ni',v,a)
        radius=np.abs(a)@half
        hit &= (projection.min(axis=1)<=radius+1e-10)&(projection.max(axis=1)>=-radius-1e-10)
    return int(hit.sum())

before=ET.parse(BASE).getroot();after=ET.parse(OUT).getroot()
old_links={e.get('name'):ET.tostring(e) for e in before.findall('link')}
old_joints={e.get('name'):ET.tostring(e) for e in before.findall('joint')}
assert all(ET.tostring(after.find("link[@name='%s']"%k))==v for k,v in old_links.items())
assert all(ET.tostring(after.find("joint[@name='%s']"%k))==v for k,v in old_joints.items())
assert len(after.findall('link'))==len(old_links)+1
assert len(after.findall('joint'))==len(old_joints)+1
joints=after.findall('joint');links=after.findall('link')
assert len({l.get('name') for l in links})==len(links)
assert len({j.find('child').get('link') for j in joints})==len(joints)
assert len([j for j in joints if j.get('type')!='fixed'])==20
assert (ROOT/'as2piper/legged_gym/legged_gym/envs/widowGo1/widowGo1_config.py').read_bytes()==(ROOT/'upstream/Deep-Whole-Body-Control/legged_gym/legged_gym/envs/widowGo1/widowGo1_config.py').read_bytes()
for m in after.findall('.//mesh'):
    assert (DIR/m.get('filename')).is_file()

pose={}
for leg in ('FL','FR','RL','RR'):
    pose.update({leg+'_hip_joint':0,leg+'_thigh_joint':.8,leg+'_calf_joint':-1.6})
pose.update({'piper_joint'+str(i):v for i,v in enumerate([0,.76,-.89,0,.45,0],1)})
pose.update(piper_gripper_joint1=.049,piper_gripper_joint2=-.049)
frames={'base_link':np.eye(4)}
pending=joints[:]
while pending:
    rest=[]
    for j in pending:
        p=j.find('parent').get('link');c=j.find('child').get('link')
        if p not in frames:
            rest.append(j);continue
        t=origin(j.find('origin'));move=np.eye(4);q=pose.get(j.get('name'),0.)
        if j.get('type')!='fixed':
            limit=j.find('limit')
            assert float(limit.get('lower','-inf'))<=q<=float(limit.get('upper','inf'))
            a=xyz(j.find('axis').get('xyz'));a=a/np.linalg.norm(a)
            if j.get('type')=='prismatic':move[:3,3]=a*q
            else:
                ax,ay,az=a;K=np.array([[0,-az,ay],[az,0,-ax],[-ay,ax,0]])
                move[:3,:3]=np.eye(3)+math.sin(q)*K+(1-math.cos(q))*(K@K)
        frames[c]=frames[p]@t@move
    assert len(rest)<len(pending),'Disconnected graph'
    pending=rest
assert len(frames)==len(links)
log=json.loads((ROOT/'reports/orin64_asset.json').read_text())
center=np.array(log['center_xyz_in_as2_base_m']);half=np.array(log['dimensions_m'])/2
mesh_hits={}; geometry=[]
for l in links:
    name=l.get('name')
    if name=='jetson_agx_orin64_link':continue
    shells=l.findall('collision')
    if not any(c.find('geometry/mesh') is not None for c in shells):
        shells=shells+l.findall('visual')
    for collision in shells:
        m=collision.find('geometry/mesh')
        if m is None:continue
        p=DIR/m.get('filename')
        if p.suffix.lower()!='.stl':continue
        verts=triangles(p)*xyz(m.get('scale','1 1 1'))
        t=frames[name]@origin(collision.find('origin'))
        verts=verts@t[:3,:3].T+t[:3,3]
        count=surface_hits(verts,center,half)
        if count:mesh_hits[name]=mesh_hits.get(name,0)+count
        geometry.append((name,verts))
# Render the collision mesh shell plus the existing plate and new devkit envelope.
fig=plt.figure(figsize=(12,5))
for n,(elev,azim) in enumerate(((12,-90),(55,-135)),1):
    ax=fig.add_subplot(1,2,n,projection='3d')
    for name,verts in geometry:
        drawn=verts[::max(1,len(verts)//2000)]
        color='#4c8cb5' if name.startswith('piper') else '#b3bcc3'
        ax.add_collection3d(Poly3DCollection(drawn,facecolors=color,edgecolors='none',alpha=.5))
    for name,color in [('mount_plate','#c6a245'),('jetson_agx_orin64_link','#e65b35')]:
        l=after.find("link[@name='%s']"%name)
        visual=l.find('visual');box=visual.find('geometry/box')
        h=xyz(box.get('size'))/2
        verts=np.array([[i*h[0],j*h[1],k*h[2]] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
        t=frames[name]@origin(visual.find('origin'));verts=verts@t[:3,:3].T+t[:3,3]
        faces=[[verts[i] for i in f] for f in ((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))]
        ax.add_collection3d(Poly3DCollection(faces,facecolors=color,edgecolors='#333333',alpha=.9,linewidths=.3))
    ax.set(xlim=(-.35,.45),ylim=(-.4,.4),zlim=(-.4,.4),xlabel='X (forward), m',ylabel='Y, m',zlabel='Z, m')
    ax.set_box_aspect((1,1,1));ax.view_init(elev=elev,azim=azim)
fig.suptitle('Center mount + Orin devkit (orange) | static FK geometry preview')
fig.tight_layout();fig.savefig(ROOT/'reports/orin64_layout.png',dpi=150);plt.close(fig)
validation={'xml_tree':'passed','original_links_and_joints_unchanged':True,'action_scale_revert':'byte-identical to upstream config','movable_dofs':20,'relative_meshes':'all present','nominal_pose_rad_m':pose,'mesh_triangle_intersections_at_nominal_pose':mesh_hits,'limitations':'Triangle-surface check only, no containment/primitive collision, motion sweep, thermal, mounting strength or dynamics validation.', 'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}
(ROOT/'reports/orin64_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(validation,indent=2))
assert not mesh_hits,'Nominal-pose Orin/mesh intersection detected'
