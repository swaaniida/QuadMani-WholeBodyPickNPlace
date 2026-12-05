#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AS2+PiPER+UMI gripper: shape-based assembly, two actuated finger DOFs.

Does NOT modify the 18-DOF base URDF, the old preview, or VBC training code.
Official PiPER flange/gripper body are kept; printed PLA bracket and TPU insert
are aligned using their matching 22 mm slot/thickness, not the print-bed origin.
Both fingers use official prismatic kinematics; simulation drive must synchronize
q1=+opening/2, q2=-opening/2. Actual hardware has one coupled gripper motor.

Important: official finger-to-custom PLA fastener transform and part masses
are not known; config values are adjustable engineering estimates. This file
must not be treated as validated hardware CAD/physics or deployed to RL without
contact, fitting, mass and self-collision checks.
"""
from pathlib import Path
from copy import deepcopy
import os, json, math, shutil, struct
import xml.etree.ElementTree as ET

WORK = Path(__file__).resolve().parents[1]
ASSET = Path(os.environ.get('AS2PIPER_ASSET_DIR', str(WORK / 'low-level/resources/robots/as2piper')))
SRC = Path(os.environ.get('PIPER_GRIPPER_XACRO',
    '/data/team/users/suhwan/robot-sources/agx_arm_urdf/piper/urdf/piper_with_gripper_description.xacro'))
CONFIG = Path(os.environ.get('UMI_GRIPPER_CONFIG', str(WORK / 'tools/umi_gripper_actuated.json')))
IN_URDF = ASSET/'urdf/as2piper.urdf'
OUT = ASSET/'urdf/as2piper_umi_actuated.urdf'


def die(msg):
    raise SystemExit(msg)

def stl_bounds(path):
    raw = path.read_bytes()
    if len(raw) >= 84:
        count = struct.unpack_from('<I', raw, 80)[0]
        if len(raw) == 84 + 50*count:
            lo=[float('inf')]*3; hi=[-float('inf')]*3
            for k in range(count):
                row=struct.unpack_from('<9f',raw,84+50*k+12)
                for j in range(0,9,3):
                    for i in range(3):
                        lo[i]=min(lo[i],row[j+i]);hi[i]=max(hi[i],row[j+i])
            return lo,hi
    import re
    vertices=re.findall(rb'\bvertex\s+([\-+.0-9eE]+)\s+([\-+.0-9eE]+)\s+([\-+.0-9eE]+)',raw)
    if not vertices: die('Invalid STL: '+str(path))
    return [min(float(p[i]) for p in vertices) for i in range(3)], [max(float(p[i]) for p in vertices) for i in range(3)]


def vals(a):return ' '.join('{:.9g}'.format(v) for v in a)

def xyz_origin(parent,xyz=(0,0,0),rpy=(0,0,0)):
    return ET.SubElement(parent,'origin',xyz=vals(xyz),rpy=vals(rpy))


def geometry_mesh(parent,filename,scale=0.001):
    geo=ET.SubElement(parent,'geometry')
    ET.SubElement(geo,'mesh',filename=filename,scale=vals((scale,)*3))


def box_collision(parent,size,xyz):
    c=ET.SubElement(parent,'collision')
    xyz_origin(c,xyz)
    ET.SubElement(ET.SubElement(c,'geometry'),'box',size=vals(size))

# Check paths first: user moved to low-level/resources/robots/as2piper.
for p in (IN_URDF,SRC,ASSET/'meshes/umi/umi_pla.stl',ASSET/'meshes/umi/umi_tpu.stl'):
    if not p.is_file(): die('Missing required file: '+str(p))

PLA=ASSET/'meshes/umi/umi_pla.stl'
TPU=ASSET/'meshes/umi/umi_tpu.stl'
plo,phi=stl_bounds(PLA)
tlo,thi=stl_bounds(TPU)
psize=[phi[i]-plo[i] for i in range(3)]
tsize=[thi[i]-tlo[i] for i in range(3)]
# Printer CAD: PLA cavity lies between PLA Y~7.5 and ~29.5 mm and opens
# towards PLA +Z; TPU long dimension is print X, its thickness is print Z.
assert abs(psize[0]-tsize[1])<0.15, 'PLA width (X) and TPU width (Y) mismatch'
assert abs(tsize[2]-22.0)<0.15, 'TPU thickness changed: inspect insertion direction'
DEFAULT = {
  '_note':'PROVISIONAL fit, not CAD-verified. PLA U-back against finger rail; TPU long +X inserted in PLA +Z slot.',
  'stl_scale_to_m':0.001,
  'pla_slot_y_min_mm':7.5,
  'pla_slot_y_max_mm':29.5,
  'tpu_insertion_start_mm':8.0,
  'finger_mount_offset_y_m':0.0,
  'pla_mass_kg_each':0.023,
  'tpu_mass_kg_each':0.055,
  'open_finger1_m':0.05,
  'open_finger2_m':-0.05,
  'plaframe_to_finger_rail_xyz_m':[0.0,0.0,0.0],
  'finger_mount_rpy_rad':[0.0,0.0,0.0],
  'gripper_base_joint_rpy_override_rad':None,
  'keep_official_chassis':True
}
if not CONFIG.exists():
    CONFIG.parent.mkdir(parents=True,exist_ok=True)
    CONFIG.write_text(json.dumps(DEFAULT,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Created assembly configuration:',CONFIG)
cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
scale=float(cfg['stl_scale_to_m'])
if abs(scale-.001)>1e-8: die('Expected STL exported in millimetres; recheck scaling.')
slot_y0=float(cfg['pla_slot_y_min_mm']);slot_y1=float(cfg['pla_slot_y_max_mm'])
if abs((slot_y1-slot_y0)-tsize[2])>0.2:
    die('TPU is not thickness-matched to PLA cavity: check geometry and config')
insert=float(cfg['tpu_insertion_start_mm'])*scale
if insert<6.0*scale or insert>25.0*scale:
    die('TPU insertion_start should clear PLA backplate and overlap U walls (6..25 mm).')
base_xyz=list(map(float,cfg.get('plaframe_to_finger_rail_xyz_m',[0,0,0])))
mount_rpy=list(map(float,cfg.get('finger_mount_rpy_rad',[0,0,0])))
if len(base_xyz)!=3 or len(mount_rpy)!=3:die('Mount offsets and RPY must contain 3 entries')
if any(abs(x)>1e-9 for x in mount_rpy):
    die('Nonzero finger mounting rotation requires rechecking all collision geometry and TCP; leave zeros for now.')
open1=float(cfg['open_finger1_m']);open2=float(cfg['open_finger2_m'])
if not (0<=open1<=.05 and -.05<=open2<=0):die('Open target outside official joint limits')

base=ET.parse(str(IN_URDF)).getroot()
source=ET.parse(str(SRC)).getroot()
links={x.get('name'):x for x in source.findall('link')}
joints={x.get('name'):x for x in source.findall('joint')}
for required in ('flange_link','gripper_base','gripper_link1','gripper_link2'):
    if required not in links:die('Official PiPER link missing: '+required)
for required in ('flange_joint','gripper_base_joint','gripper_joint1','gripper_joint2'):
    if required not in joints:die('Official PiPER joint missing: '+required)

PIPER_SRC=SRC.parents[1]/'meshes'
GRIPPER_SRC=SRC.parents[2]/'agx_gripper/meshes'
PREFIX='package://agx_arm_description/agx_arm_urdf/'
def convert_official_mesh(m):
    name=m.get('filename','')
    if not name.startswith(PREFIX):die('Unsupported official mesh URI '+name)
    name=name[len(PREFIX):]
    if name.startswith('piper/meshes/'):
        sub=name[len('piper/meshes/'):]; opts=[PIPER_SRC,GRIPPER_SRC]
    elif name.startswith('agx_gripper/meshes/'):
        sub=name[len('agx_gripper/meshes/'):]; opts=[GRIPPER_SRC,PIPER_SRC]
    else:die('Unknown official package mesh path '+name)
    rel=Path(sub)
    if rel.is_absolute() or '..' in rel.parts:die('Illegal mesh path')
    dst=ASSET/'meshes/piper'/rel
    if not dst.is_file():
        found=next((p/rel for p in opts if (p/rel).is_file()),None)
        if found is None:die('Official mesh missing '+str(rel))
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(str(found),str(dst))
        print('Copied official mesh:',str(rel))
    m.set('filename','../meshes/piper/'+rel.as_posix())

rename={'link6':'piper_link6','flange_link':'piper_flange_link',
        'gripper_base':'piper_gripper_base','gripper_link1':'piper_gripper_link1',
        'gripper_link2':'piper_gripper_link2'}

# Place PLA U in the finger frame. PLA is printer-aligned: print Z points
# out of the U, print Y spans its two walls, print X spans its 33-mm width.
# R=Rz(pi)*Rx(pi/2) : [x,y,z]_PLA -> [-x,z,y]_finger (a proper rotation).
# Both stock finger frames are themselves opposite by 180 degrees.
# TPU: print +X length -> finger +Y (toward grasp tip), print Z thickness
# -> finger +Z (22-mm U channel), print Y width -> finger -X.
# R=Rz(pi/2): [x,y,z]_TPU -> [-y,x,z]_finger.
pxmid=.5*(plo[0]+phi[0]);pymid=.5*(plo[1]+phi[1]);pzmin=plo[2]
tx0=tlo[0];tymid=.5*(tlo[1]+thi[1]);tzmid=.5*(tlo[2]+thi[2]);
Ym=float(cfg['finger_mount_offset_y_m'])
pla_origin=(base_xyz[0]+pxmid*scale,
            base_xyz[1]+Ym-pzmin*scale,
            base_xyz[2]-pymid*scale)
tpu_origin=(base_xyz[0]+tymid*scale,
            base_xyz[1]+Ym+insert-tx0*scale,
            base_xyz[2]-tzmid*scale)

# Add model links. No additional dummy/virtual gripper actuator from upstream
# (<joint name="gripper">) because it introduces a third independent DOF.
for lname in ('flange_link','gripper_base','gripper_link1','gripper_link2'):
    l=deepcopy(links[lname]);l.set('name',rename[lname])
    if lname.startswith('gripper_link'):
        for child in list(l):
            if child.tag in ('visual','collision','inertial'):l.remove(child)
        for kind,path,origin,rpy,color in [
            ('pla',PLA,pla_origin,(math.pi/2,0,math.pi),(.18,.18,.20,1)),
            ('tpu',TPU,tpu_origin,(0,0,math.pi/2),(.06,.06,.07,1))
        ]:
            vis=ET.SubElement(l,'visual',name='umi_'+kind)
            xyz_origin(vis,origin,rpy)
            geometry_mesh(vis,'../meshes/umi/'+path.name,scale)
            mat=ET.SubElement(vis,'material',name='umi_'+kind)
            ET.SubElement(mat,'color',rgba=vals(color))
        # Simplified multi-box contact proxies, not remeshed source triangles.
        x0,y0,z0=base_xyz
        back_thickness=.0065
        box_collision(l,(psize[0]*scale,back_thickness,psize[1]*scale),
                      (x0,y0+Ym+back_thickness/2,z0))
        wall_thickness=slot_y0*scale # 7.5 mm each
        wall_length=(psize[2]*scale-back_thickness)
        wall_center_y=y0+Ym+back_thickness+wall_length/2
        zwall=(slot_y0+slot_y1)/2*scale # not used, symmetric offset below
        # y in PLA -> Z in finger; two wall centers relative PLA Y midpoint
        for wall_y in ((plo[1]+slot_y0)/2,(slot_y1+phi[1])/2):
            box_collision(l,(psize[0]*scale,wall_length,wall_thickness),
                          (x0,wall_center_y,z0+(wall_y-pymid)*scale))
        # Rectangular approximation of TPU, including visible free tip.
        box_collision(l,(tsize[1]*scale,tsize[0]*scale,tsize[2]*scale),
                      (x0,y0+Ym+insert+tsize[0]*scale/2,z0))
        # Mass/inertia estimates; link carries the assembly and remains one DOF.
        mpla=float(cfg['pla_mass_kg_each']);mtpu=float(cfg['tpu_mass_kg_each'])
        if mpla<=0 or mtpu<=0:die('Masses must be positive')
        mass=mpla+mtpu
        centers=[(x0,y0+Ym+psize[2]*scale/2,z0),
                 (x0,y0+Ym+insert+tsize[0]*scale/2,z0)]
        masses=[mpla,mtpu]
        cy=sum(m*c[1] for m,c in zip(masses,centers))/mass
        inert=ET.SubElement(l,'inertial')
        xyz_origin(inert,(x0,cy,z0))
        ET.SubElement(inert,'mass',value='{:.9g}'.format(mass))
        # Parallel-axis contribution plus enclosing-box inertia estimate.
        sizes=[(psize[0]*scale,psize[2]*scale,psize[1]*scale),
               (tsize[1]*scale,tsize[0]*scale,tsize[2]*scale)]
        ix=iy=iz=0.0
        for m,(sx,sy,sz),center in zip(masses,sizes,centers):
            dx,dy,dz=center[0]-x0,center[1]-cy,center[2]-z0
            ix+=m*(sy**2+sz**2)/12+m*(dy*dy+dz*dz)
            iy+=m*(sx**2+sz**2)/12+m*(dx*dx+dz*dz)
            iz+=m*(sx**2+sy**2)/12+m*(dx*dx+dy*dy)
        ET.SubElement(inert,'inertia',ixx=str(ix),ixy='0',ixz='0',
                      iyy=str(iy),iyz='0',izz=str(iz))
    for mesh in l.findall('.//mesh'):
        if mesh.get('filename','').startswith('package://'):
            convert_official_mesh(mesh)
    base.append(l)

for jname in ('flange_joint','gripper_base_joint','gripper_joint1','gripper_joint2'):
    j=deepcopy(joints[jname]); j.set('name','piper_'+jname)
    for tag in ('parent','child'):
        elem=j.find(tag)
        if elem is None or elem.get('link') not in rename:die('Unknown '+tag+' in '+jname)
        elem.set('link',rename[elem.get('link')])
    if jname.startswith('gripper_joint'):
        j.set('type','prismatic')
        # Remove mimic because Isaac Gym does not automatically enforce the
        # one-actuator hardware coupling. Control both joints together.
        for tag in ('mimic','safety_controller'):
            for elem in j.findall(tag):j.remove(elem)
        dyn=j.find('dynamics')
        if dyn is None:dyn=ET.SubElement(j,'dynamics')
        dyn.set('damping','1.0');dyn.set('friction','0.0')
    if jname=='gripper_base_joint' and cfg.get('gripper_base_joint_rpy_override_rad') is not None:
        desired=list(map(float,cfg['gripper_base_joint_rpy_override_rad']))
        if len(desired)!=3:die('gripper_base_joint_rpy_override_rad must contain 3 angles')
        j.find('origin').set('rpy',vals(desired))
        print('WARNING: non-OEM gripper base orientation override:',desired)
    base.append(j)

# Nominal TCP midway between fully-open fingertips; a fixed reference for WBC.
# The moving fingertip pair cannot be represented by one fixed endpoint in all
# open/close configurations. It is used ONLY while both grippers are held open.
tcp_len=Ym+insert+tsize[0]*scale
# Both official finger joint origins are (0,0,0.138) from gripper_base;
# local +Y points toward gripper_base +Z on joint1 (and joint2).
finger_origin=joints['gripper_joint1'].find('origin')
fz=float(finger_origin.get('xyz','0 0 0.138').split()[2])
tcp=ET.SubElement(base,'link',name='piper_umi_nominal_tcp')
# A tiny nonzero inertial avoids simulators assigning an arbitrary default
# mass to a massless frame when fixed-joint collapsing is disabled.
tcp_inertia=ET.SubElement(tcp,'inertial')
xyz_origin(tcp_inertia)
ET.SubElement(tcp_inertia,'mass',value='0.00001')
ET.SubElement(tcp_inertia,'inertia',ixx='1e-9',ixy='0',ixz='0',iyy='1e-9',iyz='0',izz='1e-9')
tcp_j=ET.SubElement(base,'joint',name='piper_umi_tcp_joint',type='fixed')
ET.SubElement(tcp_j,'parent',link='piper_gripper_base')
ET.SubElement(tcp_j,'child',link='piper_umi_nominal_tcp')
xyz_origin(tcp_j,(0,0,fz+tcp_len))

# Validate topology, actual mesh paths, DOF count and gripper contract.
seen_links=[x.get('name') for x in base.findall('link')]
seen_joints=[x.get('name') for x in base.findall('joint')]
assert len(seen_links)==len(set(seen_links)),'Duplicate links'
assert len(seen_joints)==len(set(seen_joints)),'Duplicate joints'
for j in base.findall('joint'):
    for key in ('parent','child'):
        assert j.find(key).get('link') in set(seen_links),(j.get('name'),key)
dofs=[j.get('name') for j in base.findall('joint') if j.get('type') in ('revolute','continuous','prismatic')]
assert len(dofs)==20,(len(dofs),dofs)
assert dofs[-2:]==['piper_gripper_joint1','piper_gripper_joint2'],dofs[-2:]
for mesh in base.findall('.//mesh'):
    fn=mesh.get('filename','')
    if fn.startswith('../meshes/'):
        assert (ASSET/'urdf'/fn).resolve().is_file(),fn
# ElementTree.indent() introduced in Python3.9; don't call on AstraGo's Python3.8.
ET.ElementTree(base).write(str(OUT),encoding='utf-8',xml_declaration=True)
ET.parse(str(OUT))

# A second, STATIC open-position file exists for VS Code visualization only.
# Real simulation/training MUST load the 20-DOF ..._actuated.urdf above.
static = deepcopy(base)
for j in static.findall('joint'):
    n=j.get('name')
    if n not in ('piper_gripper_joint1','piper_gripper_joint2'):
        continue
    q=open1 if n.endswith('1') else open2
    origin=j.find('origin')
    roll,pitch,yaw=[float(x) for x in origin.get('rpy','0 0 0').split()]
    tx,ty,tz=[float(x) for x in origin.get('xyz','0 0 0').split()]
    ax,ay,az=[float(x) for x in j.find('axis').get('xyz').split()]
    # Rz(yaw) Ry(pitch) Rx(roll) @ axis (proper URDF RPY convention)
    a1=math.cos(roll)*ay-math.sin(roll)*az
    a2=math.sin(roll)*ay+math.cos(roll)*az
    b0=math.cos(pitch)*ax+math.sin(pitch)*a2
    b1=a1
    b2=-math.sin(pitch)*ax+math.cos(pitch)*a2
    dx=math.cos(yaw)*b0-math.sin(yaw)*b1
    dy=math.sin(yaw)*b0+math.cos(yaw)*b1
    dz=b2
    origin.set('xyz',vals((tx+q*dx,ty+q*dy,tz+q*dz)))
    j.set('type','fixed')
    for tag in ('axis','limit','dynamics','mimic','safety_controller'):
        for node in j.findall(tag):j.remove(node)
STATIC_OUT=ASSET/'urdf/as2piper_umi_open_pose_preview.urdf'
ET.ElementTree(static).write(str(STATIC_OUT),encoding='utf-8',xml_declaration=True)
ET.parse(str(STATIC_OUT))
print('Generated:',OUT)
print('Static open-position VIEWER ONLY:',STATIC_OUT)
print('Link count:',len(seen_links),'DOF count:',len(dofs))
print('Gripper q(open)=',open1,open2,'; nominal TCP in gripper_base=',round(fz+tcp_len,5),'m along local Z')
print('PLA U and TPU insertion geometry set by STL bounds; one nominal open pair.')
print('WARNING: Mounting offset and printed-part mass are estimates; validate bolts, contact and collisions before RL!')
