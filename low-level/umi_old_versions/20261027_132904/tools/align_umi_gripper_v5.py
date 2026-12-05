#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V5: rotate BOTH UMI printed finger assemblies by +90 deg about the
PiPER gripper longitudinal axis, then seat their PLA mounting backs on
OEM gripper rail mesh. Input: V4 OPEN candidate or V4 actuated candidate.
Output: actuated 20 DOF URDF + fixed-open 18 DOF VIEWER URDF.

Important: visual geometry contact != validated screw fastening; printed
part mass/collision are estimates. Do not use for contact-RL yet.
Python 3.8+, numpy. No pycollada required.
"""
import math
import json
import struct
import re
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'low-level/resources/robots/as2piper'
SOURCE = ASSET/'urdf/as2piper_umi_actuated_v4_candidate.urdf'
OUT = ASSET/'urdf/as2piper_umi_actuated_v5.urdf'
OPEN = ASSET/'urdf/as2piper_umi_open_pose_v5.urdf'
REPORT = ROOT/'tools/umi_v5_alignment_report.json'


def err(msg):
    raise RuntimeError(msg)


def v3(s):
    return np.asarray([float(x) for x in s.split()], dtype=np.float64)


def xyz(a):
    return ' '.join('%.11g' % float(x) for x in a)


def rot(rpy):
    r,p,y=map(float,rpy)
    cr,sr=math.cos(r),math.sin(r)
    cp,sp=math.cos(p),math.sin(p)
    cy,sy=math.cos(y),math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp,cp*sr,cp*cr]])


def euler(R):
    pitch=math.asin(float(np.clip(-R[2,0],-1,1)))
    if abs(math.cos(pitch))>1e-8:
        roll=math.atan2(R[2,1],R[2,2]);yaw=math.atan2(R[1,0],R[0,0])
    else:
        roll=0.;yaw=math.atan2(-R[0,1],R[1,1])
    return np.array([roll,pitch,yaw])


def named(root, tag, name):
    el=root.find("%s[@name='%s']"%(tag,name))
    if el is None:err('Not found: %s %s'%(tag,name))
    return el


def joint_frame(root,i,q):
    j=named(root,'joint','piper_gripper_joint%d'%i)
    o=j.find('origin')
    R=rot(v3(o.get('rpy','0 0 0')))
    t=v3(o.get('xyz','0 0 0'))+q*(R@v3(j.find('axis').get('xyz')))
    return R,t


def stl(path):
    data=path.read_bytes()
    if len(data)>=84:
        n=struct.unpack_from('<I',data,80)[0]
        if len(data)==84+50*n:
            dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')])
            return np.frombuffer(data,dtype=dtype,count=n,offset=84)['v'].astype(np.float64).reshape(-1,3)
    rows=re.findall(rb'\bvertex\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)',data)
    if not rows:err('Cannot read STL '+str(path))
    return np.asarray([[float(x) for x in r] for r in rows])


def collada_vertices(path):
    """Extract geometry POSITION arrays in their authored mesh coordinates.
    This handles common CAD-export DAE; deliberately refuses suspicious scales.
    """
    if not path.is_file() or path.stat().st_size==0:
        return None,'Visual DAE missing or empty'
    try:
        r=ET.parse(str(path)).getroot()
        unit=next((e for e in r.iter() if e.tag.endswith('}unit') or e.tag=='unit'),None)
        scale=float(unit.get('meter','1')) if unit is not None else 1.
        out=[]
        for src in r.iter():
            if not (src.tag.endswith('}source') or src.tag=='source'):continue
            sid=src.get('id','').lower()
            if 'position' not in sid and 'vertex' not in sid: continue
            arr=next((e for e in src if e.tag.endswith('float_array')),None)
            if arr is None or not (arr.text or '').strip():continue
            vals=np.fromstring(arr.text,sep=' ')
            if len(vals)%3!=0:continue
            out.append(vals.reshape(-1,3)*scale)
        if not out:return None,'No supported POSITION array in DAE'
        p=np.vstack(out)
        bounds=p.min(axis=0),p.max(axis=0)
        if max(np.max(np.abs(p)),0)>2. or p[:,2].max()<.03:
            return None,'DAE coordinates need scene transforms or scale validation'
        return p,'Visual DAE vertex coordinates'
    except Exception as ex:
        return None,'Could not parse visual DAE: '+str(ex)


def link_parts(root,i):
    l=named(root,'link','piper_gripper_link%d'%i)
    visuals={v.get('name'):v for v in l.findall('visual')}
    return l,visuals


def world_part_vertices(root,i,part,q):
    Rj,tj=joint_frame(root,i,q)
    _,vs=link_parts(root,i)
    v=vs.get('umi_'+part)
    if v is None:err('UMI visual missing')
    o=v.find('origin')
    Rv=rot(v3(o.get('rpy','0 0 0')));tv=v3(o.get('xyz','0 0 0'))
    mesh=v.find('geometry/mesh')
    mpath=(ASSET/'urdf'/mesh.get('filename')).resolve()
    s=v3(mesh.get('scale','1 1 1'))
    raw=stl(mpath)*s
    return (Rj@(Rv@raw.T+tv[:,None])+tj[:,None]).T


def apply_link_transform(root,i,theta,pivot_world,translation_world):
    """Rotate mesh poses, collision proxies, and inertial with the printed
    assembly as one rigid group about a constant pivot in gripper_base frame.
    Never rotate PiPER rail or the prismatic joint axes.
    """
    q=.05 if i==1 else -.05
    Rj,tj=joint_frame(root,i,q)
    Q=rot([0,0,theta])
    Qlocal=Rj.T@Q@Rj
    pivot_local=Rj.T@(pivot_world-tj)
    dlocal=Rj.T@translation_world
    link,_=link_parts(root,i)
    elems=list(link.findall('visual'))+list(link.findall('collision'))+list(link.findall('inertial'))
    for el in elems:
        o=el.find('origin')
        if o is None:err('Missing origin: '+str(el.tag))
        R=rot(v3(o.get('rpy','0 0 0')))
        t=v3(o.get('xyz','0 0 0'))
        Rnew=Qlocal@R
        tnew=pivot_local+Qlocal@(t-pivot_local)+dlocal
        o.set('rpy',xyz(euler(Rnew)))
        o.set('xyz',xyz(tnew))
        # Rotate inertia tensor because inertial origin rpy was rotated.
        # The inertia entries themselves are expressed in inertial coordinates.
    return


def main():
    if not SOURCE.is_file():err('V4 candidate input missing: '+str(SOURCE))
    root=ET.parse(str(SOURCE)).getroot()
    dofs=[j for j in root.findall('joint') if j.get('type') in ('revolute','continuous','prismatic')]
    if len(dofs)!=20:err('Expected 20 DOF input, not '+str(len(dofs)))
    q={1:.05,2:-.05}
    # V4: PLA print z-min is its U-backed flat mounting face;
    # original TPU print -Y is the long smooth contact face. These
    # normals must be rotated so they face the opposing finger.
    raw_pla=stl(ASSET/'meshes/umi/umi_pla.stl')*.001
    zmin=raw_pla[:,2].min()
    plane=raw_pla[np.abs(raw_pla[:,2]-zmin)<.0006]
    if len(plane)<10:err('PLA printed mounting plane cannot be identified')
    initial={}
    for i in (1,2):
        p=world_part_vertices(root,i,'pla',q[i])
        initial[i]=p
        print('Finger %d PLA initial bounds (mm): '%i,np.round(p.min(axis=0)*1000,2),np.round(p.max(axis=0)*1000,2))
    # Real visual DAE is preferred because original STL omits part of
    # the sliding rails. Never claim CAD fit from collision STL alone.
    oem=ASSET/'meshes/piper'
    visual,visual_status=collada_vertices(oem/'dae/gripper_base.dae')
    collision=stl(oem/'gripper_base.stl')
    if visual is None:
        rail=collision
        source_name='collision STL ONLY ('+visual_status+')'
    else:
        # DAE meshes can include body screws/wrist housing; restrict to
        # gripper-base region, and use the two PLA plate footprints.
        rail=visual
        source_name=visual_status
    print('OEM surface reference:',source_name)
    print('OEM bounds (mm):',np.round(rail.min(0)*1000,1),np.round(rail.max(0)*1000,1))
    # The +90 rotation is in the SAME gripper_base coordinate frame for
    # both fingers, NOT +90 separately in mirrored finger frames.
    theta=math.pi/2
    # Source V4 has mirrored finger joints: we rotate about each finger's
    # true PLA backplate centroid. That preserves its attachment XY site.
    for i in (1,2):
        Rj,tj=joint_frame(root,i,q[i]);v=link_parts(root,i)[1]['umi_pla'];o=v.find('origin')
        Rv=rot(v3(o.get('rpy')));tv=v3(o.get('xyz'))
        back=(Rj@(Rv@plane.T+tv[:,None])+tj[:,None]).T
        pivot=back.mean(axis=0)
        apply_link_transform(root,i,theta,pivot,np.zeros(3))
    # Verify actual TPU contact face: STL -Y -> +Y for finger1 and -Y for finger2.
    expected={1:np.array([0.,1.,0.]),2:np.array([0.,-1.,0.])}
    for i in (1,2):
        Rj,_=joint_frame(root,i,q[i]);_,vs=link_parts(root,i)
        def direction(part,d):
            return Rj@rot(v3(vs['umi_'+part].find('origin').get('rpy')))@np.array(d,dtype=float)
        tpu_smooth=direction('tpu',[0,-1,0])
        tpu_length=direction('tpu',[1,0,0])
        pla_length=direction('pla',[0,0,1])
        print('Finger%d contact normal %s, TPU length %s, PLA opening %s'%(i,xyz(tpu_smooth),xyz(tpu_length),xyz(pla_length)))
        if np.dot(tpu_smooth,expected[i]) <.999 or np.dot(tpu_length,[0,0,1])<.999 or np.dot(pla_length,[0,0,1])<.999:
            err('Finger%d 90-degree rotation or contact side is incorrect'%i)
    # Identify elevated rail surface *beneath PLA mounting plates*,
    # using projected XY footprint rather than a single nearest vertex.
    # Mounting-plane center and in-plane width determined from actual STL.
    contact_stats=[]
    for i in (1,2):
        all_pla=world_part_vertices(root,i,'pla',q[i])
        # The printed mounting plane stays at constant world Z after yaw rotation.
        Rj,tj=joint_frame(root,i,q[i]);vs=link_parts(root,i)[1];o=vs['umi_pla'].find('origin')
        Rv=rot(v3(o.get('rpy')));tv=v3(o.get('xyz'))
        back=(Rj@(Rv@plane.T+tv[:,None])+tj[:,None]).T
        backheight=float(np.median(back[:,2]))
        xmin,xmax=np.percentile(back[:,0],[5,95]);ymin,ymax=np.percentile(back[:,1],[5,95])
        # OEM rail point must fall under the PLA backplate footprint.
        mask=(rail[:,0]>=xmin-.002)&(rail[:,0]<=xmax+.002)&(rail[:,1]>=ymin-.002)&(rail[:,1]<=ymax+.002)&(rail[:,2]>.03)&(rail[:,2]<.22)
        on_foot=rail[mask]
        if len(on_foot)<15:
            # Don't invent mounting height when DAE topology lacks contact triangles.
            err('No reliable OEM rail points beneath finger%d PLA. Print DAE/rail mesh bounds for diagnosis.'%i)
        z90=float(np.percentile(on_foot[:,2],90));zmax=float(on_foot[:,2].max())
        # A max-envelope seat avoids allowing protruding rail triangles
        # to enter the PLA plate. Do NOT seat on p90, which can penetrate.
        top=zmax
        desired=top+.0007
        dz=desired-backheight
        apply_link_transform(root,i,0.,np.zeros(3),np.array([0,0,dz]))
        contact_stats.append({'finger':i,'pla_bottom_mm_before':1000*backheight,
                              'rail_under_plate_p90_mm':1000*z90,
                              'rail_under_plate_max_mm':1000*zmax,
                              'pla_lift_mm':1000*dz,
                              'estimated_back_clearance_mm':1000*(desired-top),
                              'number_rail_samples':int(len(on_foot))})
        print('Finger%d: rail under plate p90 %.2f mm, max %.2f mm, lift %+0.2f mm'%
              (i,z90*1000,zmax*1000,dz*1000))
    # Side-to-side clearance after rotation and re-seating.
    meshes={}
    for i in (1,2):
        meshes[i]=np.vstack([world_part_vertices(root,i,p,q[i]) for p in ('pla','tpu')])
    gap=float(meshes[2][:,1].min()-meshes[1][:,1].max())
    print('Open finger lateral AABB gap (mm):',round(gap*1000,2))
    if gap<.004:err('Rotated fingers still overlap or <4mm open clearance')
    # TCP is attached to gripper_base, not to finger1. Its Z is set to the
    # mean of the current TPU distal tips while gripper is fully open.
    tip=[]
    for i in (1,2):tip.append(float(world_part_vertices(root,i,'tpu',q[i])[:,2].max()))
    if abs(tip[0]-tip[1])>.003:err('Finger tips differ by >3mm after seating')
    tcpp=named(root,'joint','piper_umi_tcp_joint').find('origin')
    tcp_xyz=v3(tcpp.get('xyz'))
    tcp_xyz[2]=np.mean(tip)
    tcpp.set('xyz',xyz(tcp_xyz))
    root.insert(0,ET.Comment('V5 geometry prototype: 90deg rotated printed fingers, seated on OEM rail geometry. Printed part physics and fasteners require validation.'))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(root).write(str(OUT),encoding='utf-8',xml_declaration=True)
    fixed=deepcopy(root)
    for i in (1,2):
        j=named(fixed,'joint','piper_gripper_joint%d'%i)
        R=rot(v3(j.find('origin').get('rpy','0 0 0')))
        o=j.find('origin')
        o.set('xyz',xyz(v3(o.get('xyz'))+q[i]*(R@v3(j.find('axis').get('xyz')))))
        j.set('type','fixed')
        for node in list(j):
            if node.tag in ('axis','limit','dynamics','mimic','safety_controller'):j.remove(node)
    ET.ElementTree(fixed).write(str(OPEN),encoding='utf-8',xml_declaration=True)
    report={'source':str(SOURCE),'rotation_about_gripper_base_Z_deg':90,
            'inner_contact_face_print_normal':[0,-1,0],
            'rail_geometry_source':source_name,
            'contacts':contact_stats,'open_gap_mm':1000*gap,
            'open_finger_positions_m':[q[1],q[2]],
            'visual_mating_only':'No bolt clearance or verified soft TPU contact; collision/inertia from source approximations.'}
    REPORT.parent.mkdir(exist_ok=True,parents=True)
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('GENERATED:',OUT,'\nOPEN VIEW:',OPEN,'\nREPORT:',REPORT)
    if visual is None:
        print('WARNING: visual DAE was not geometrically decoded. Collision STL rail height used; visual overlap may remain.')
    print('WARNING: NOT READY for contact-RL; collision/inertial parameters remain estimates.')

if __name__=='__main__': main()
