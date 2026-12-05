#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Align UMI printed finger modules to *outboard* end of PiPER's gripper rail.

INPUT: as2piper_umi_actuated.urdf (the FIRST 20-DOF builder's output),
NOT ...actuated_v2.urdf (v2 inverted the custom fingers).

OUT: as2piper_umi_actuated_v3.urdf (20 controllable DOF)
     as2piper_umi_open_pose_v3.urdf (viewer only; 18 DOF)

Geometric checks in PiPER gripper_base frame:
  - PLA U-bottom is near the finger slide/rail attachment plane (joint origin)
  - fingertip goes OUTBOARD, away from gripper base, along gripper_base +Z
  - PLA U opening points outboard, TPU lies in U slot
  - both TPU large planar inner faces point towards opposing finger
  - both fingers are separated at q1=+.05 / q2=-.05
  - both tips have equal height and reach.
The finger rail mating plane is approximated by official gripper_joint origin
(z=0.138). Bolts/clearances, masses, collisions remain PROVISIONAL.

Python 3.8 compatible. Do not use this URDF for RL contact physics until
mounting and collision geometry are mechanically validated.
"""
from pathlib import Path
from copy import deepcopy
import os, json, math, struct
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = Path(os.environ.get('AS2PIPER_ASSET_DIR', str(ROOT/'low-level/resources/robots/as2piper')))
SOURCE = ASSET/'urdf/as2piper_umi_actuated.urdf'
OUT = ASSET/'urdf/as2piper_umi_actuated_v3.urdf'
OPEN = ASSET/'urdf/as2piper_umi_open_pose_v3.urdf'
CONFIG = ROOT/'tools/umi_gripper_actuated.json'


def fail(msg): raise SystemExit('ERROR: '+str(msg))
def parse3(s): return np.array([float(v) for v in s.split()], dtype=float)
def fmt(v): return ' '.join('%.9g'%float(x) for x in v)
def rpy_matrix(v):
    roll, pitch, yaw = v
    cx,sx=math.cos(roll),math.sin(roll)
    cy,sy=math.cos(pitch),math.sin(pitch)
    cz,sz=math.cos(yaw),math.sin(yaw)
    return np.array([
        [cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
        [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
        [-sy, cy*sx, cy*cx]
    ])


def load_stl(path):
    raw=path.read_bytes()
    if len(raw)>=84:
        count=struct.unpack_from('<I', raw, 80)[0]
        if 84+50*count==len(raw):
            dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')])
            rec=np.frombuffer(raw, dtype=dtype, count=count, offset=84)
            return rec['v'].astype(float).reshape(-1,3)
    import re
    pts=re.findall(rb'\bvertex\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)',raw)
    if not pts: fail('Invalid STL '+str(path))
    return np.array([[float(v) for v in row] for row in pts])


def get(root, kind, name):
    obj=root.find("%s[@name='%s']"%(kind,name))
    if obj is None: fail('Missing %s %s'%(kind,name))
    return obj


def vis_vertices_base(root,index,kind,q):
    joint=get(root,'joint','piper_gripper_joint%d'%index)
    org=joint.find('origin')
    Rj=rpy_matrix(parse3(org.get('rpy','0 0 0')))
    tj=parse3(org.get('xyz','0 0 0'))+q*(Rj@parse3(joint.find('axis').get('xyz')))
    link=get(root,'link','piper_gripper_link%d'%index)
    visual=next((v for v in link.findall('visual') if v.get('name')=='umi_'+kind),None)
    if visual is None:fail('Missing visual umi_'+kind)
    o=visual.find('origin')
    Rv=rpy_matrix(parse3(o.get('rpy','0 0 0')))
    tv=parse3(o.get('xyz','0 0 0'))
    mesh=visual.find('geometry/mesh')
    path=(ASSET/'urdf'/mesh.get('filename')).resolve()
    if not path.is_file():fail('Mesh missing: '+str(path))
    scale=parse3(mesh.get('scale','1 1 1'))
    vertices=load_stl(path)*scale
    pts=(Rj@((Rv@vertices.T)+tv[:,None])+tj[:,None]).T
    return pts, Rj@Rv, vertices, tj, Rj, visual


def check_original(root):
    # Important: do NOT apply a second rotation to V2.
    for i in (1,2):
        link=get(root,'link','piper_gripper_link%d'%i)
        vs={v.get('name'):v for v in link.findall('visual')}
        if set(vs)!={'umi_pla','umi_tpu'}:fail('Expected two UMI visuals in each finger')
        pla_r=parse3(vs['umi_pla'].find('origin').get('rpy','0 0 0'))
        tpu_r=parse3(vs['umi_tpu'].find('origin').get('rpy','0 0 0'))
        if not (np.allclose(rpy_matrix(pla_r), rpy_matrix([math.pi/2,0,math.pi]),atol=1e-5)
                and np.allclose(rpy_matrix(tpu_r),rpy_matrix([0,0,math.pi/2]),atol=1e-5)):
            fail('Input finger mesh RPY is not ORIGINAL V1. Re-run build_as2piper_umi_actuated.py first. Do not use V2 as input.')


def validate(root,q1,q2):
    stats=[]
    for index,q in ((1,q1),(2,q2)):
        pla,Rpla,rawpla,tj,Rj,plavis=vis_vertices_base(root,index,'pla',q)
        tpu,Rtpu,rawtpu,_,_,tpuvis=vis_vertices_base(root,index,'tpu',q)
        # In gripper_base, outward should be +Z. From PLA print +Z and TPU print +X.
        outpla=Rpla@np.array([0.,0.,1.])
        outtpu=Rtpu@np.array([1.,0.,0.])
        inward=np.array([0.,1.,0.]) if index==1 else np.array([0.,-1.,0.])
        # TPU print -Z surface is the broad, smooth inward contact plane.
        contact_normal=Rtpu@np.array([0.,0.,-1.])
        print('\nFinger %d at q=%+.3f m'% (index,q))
        print('  PLA U opening axis in base:',fmt(outpla))
        print('  TPU length axis in base:',fmt(outtpu))
        print('  TPU flat inner face normal:',fmt(contact_normal))
        print('  Expected inner direction: ',fmt(inward))
        for name,arr in (('PLA',pla),('TPU',tpu)):
            print('  %s bounding box (base frame, mm): min %s / max %s'%(name,fmt(arr.min(axis=0)*1000),fmt(arr.max(axis=0)*1000)))
        if np.dot(outpla,[0,0,1])<0.999 or np.dot(outtpu,[0,0,1])<0.999:
            fail('Finger %d points BACK toward wrist; PLA backplate not at rail!'%index)
        if np.dot(contact_normal,inward)<0.999:
            fail('Finger %d inner TPU face does NOT face opposite finger'%index)
        if abs(pla[:,2].min()-tj[2])>0.002:
            fail('Finger %d PLA U-back is not flush with rail joint reference'%index)
        if abs(pla[:,0].mean()-tpu[:,0].mean())>0.002:
            fail('Finger %d PLA/TPU widths are not centered'%index)
        if (tpu[:,2].min()-pla[:,2].min())<0.006 or (tpu[:,2].min()-pla[:,2].min())>0.026:
            fail('Finger %d TPU insertion not in PLA U'%index)
        # Fit: PLA U interior: local print Y between 7.5..29.5mm; TPU print Z thickness=22mm.
        # Both are centered about the same X axis of the slot in finger frame.
        stats.append({'pla':pla,'tpu':tpu,'joint':tj})

    # True surface clearance along lateral Y in opened state.
    lower=min(stats,key=lambda s:s['joint'][1])
    upper=max(stats,key=lambda s:s['joint'][1])
    lower_mesh=np.vstack([lower['pla'],lower['tpu']]);upper_mesh=np.vstack([upper['pla'],upper['tpu']])
    clearance=upper_mesh[:,1].min()-lower_mesh[:,1].max()
    tip_error=abs(stats[0]['tpu'][:,2].max()-stats[1]['tpu'][:,2].max())
    print('\nOPEN CONFIGURATION:')
    print('  side-to-side full-mesh clearance: %.2f mm'%(clearance*1000))
    print('  distal fingertip height mismatch: %.4f mm'%(tip_error*1000))
    if clearance<0.005: fail('Open fingers overlap or clearance <5mm')
    if tip_error>0.002: fail('Asymmetric fingertip length!')
    return stats,clearance


def make_open_static(root, targets):
    result=deepcopy(root)
    for name,q in targets.items():
        j=get(result,'joint',name)
        if j.get('type')!='prismatic':fail('Expected prismatic joint '+name)
        o=j.find('origin')
        R=rpy_matrix(parse3(o.get('rpy','0 0 0')))
        xyz=parse3(o.get('xyz','0 0 0'))
        move=q*(R@parse3(j.find('axis').get('xyz')))
        o.set('xyz',fmt(xyz+move))
        j.set('type','fixed')
        for child in list(j):
            if child.tag in ('axis','limit','dynamics','mimic','safety_controller'):
                j.remove(child)
    return result


def main():
    if not SOURCE.is_file():fail('Missing original 20-DOF input: '+str(SOURCE))
    if not CONFIG.is_file():fail('Missing builder config '+str(CONFIG))
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    q1=float(cfg.get('open_finger1_m',.05));q2=float(cfg.get('open_finger2_m',-.05))
    if not (0<q1<=.05 and -.05<=q2<0):fail('Open positions out of range')
    root=ET.parse(str(SOURCE)).getroot()
    dofs=[j for j in root.findall('joint') if j.get('type') in ('revolute','continuous','prismatic')]
    if len(dofs)!=20:fail('Expected 20 DOF input, got '+str(len(dofs)))
    check_original(root)
    # KEY FIX: original PLA print +Z and TPU print +X point along finger local +Y.
    # The official finger-joint rotations map +Y to gripper_base +Z.
    # V2 erroneously inverted this and placed PLA backplate away from the rail.
    validate(root,q1,q2)
    # TCP from builder extends along +Z. Keep as is; V2's negative-Z TCP was wrong.
    tcp=get(root,'joint','piper_umi_tcp_joint').find('origin')
    if parse3(tcp.get('xyz'))[2] <= .138:
        fail('TCP has non-outboard Z: source likely modified; regenerate original V1.')
    ET.ElementTree(root).write(str(OUT),encoding='utf-8',xml_declaration=True)
    static=make_open_static(root,{'piper_gripper_joint1':q1,'piper_gripper_joint2':q2})
    ET.ElementTree(static).write(str(OPEN),encoding='utf-8',xml_declaration=True)
    ET.parse(str(OUT)); ET.parse(str(OPEN))
    print('\nSUCCESS: 20 DOF actuated model:',OUT)
    print('SUCCESS: OPEN viewer-only static model:',OPEN)
    print('IMPORTANT: actual RL config must hold BOTH gripper joint targets q1=%+.3fm, q2=%+.3fm'%(q1,q2))
    print('LIMIT: Rail/PLA mounting is referenced to official joint plane, not a CAD fastener fit.')
    print('LIMIT: Inertia/collision remain engineering estimates. Do not use in contact training yet.')

if __name__=='__main__': main()
