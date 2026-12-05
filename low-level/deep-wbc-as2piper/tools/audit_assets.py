"""Read-only XML audit; no simulator or third-party packages required."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REF = Path('/data/team/users/suhwan/vbc-as2piper')
paths = sorted((ROOT / 'resources/robots/as2piper/urdf').glob('*.urdf'))
paths += [REF / 'low-level-as2piper/resources/robots/as2piper/urdf/as2piper_plate_training.urdf',
          REF / 'low-level-as2piper/resources/robots/as2piper/urdf/as2piper_umi_actuated_v7.urdf']
results = []
for path in paths:
    root = ET.parse(path).getroot()
    joints = [j for j in root.findall('joint') if j.get('type') != 'fixed']
    meshes = []
    for mesh in root.findall('.//mesh'):
        name = mesh.get('filename', '')
        resolved = path.parent / name
        meshes.append({'filename': name, 'relative_path_exists': resolved.exists()})
    inertias = []
    for link in root.findall('link'):
        inertia = link.find('inertial/inertia')
        if inertia is not None:
            a, b, c, d, e, f = [float(inertia.get(k, '0')) for k in ('ixx','ixy','ixz','iyy','iyz','izz')]
            det = a*(d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d)
            if not (a > 0 and a*d-b*b > 0 and det > 0):
                inertias.append(link.get('name'))
    angles = [0, .76, -.89, 0, .45, 0]
    candidates = {'piper_joint'+str(i+1): v for i,v in enumerate(angles)}
    candidates.update(piper_gripper_joint1=.049, piper_gripper_joint2=-.049)
    outside = []
    for j in joints:
        limit = j.find('limit')
        if j.get('name') in candidates and limit is not None:
            val = candidates[j.get('name')]
            if not float(limit.get('lower', '-inf')) <= val <= float(limit.get('upper', 'inf')):
                outside.append(j.get('name'))
    results.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'mass_kg': sum(float(e.get('value')) for e in root.findall('link/inertial/mass')),
        'dof_count_xml': len(joints),
        'joints_xml_order_not_simulator_order': [{'name': j.get('name'), 'type': j.get('type'),
            'axis': j.find('axis').attrib if j.find('axis') is not None else None,
            'limit': j.find('limit').attrib if j.find('limit') is not None else None} for j in joints],
        'mount_and_tcp_joints': [ET.tostring(j, encoding='unicode') for j in root.findall('joint')
            if 'mount' in j.get('name','') or 'tcp' in j.get('name','') or j.get('name') == 'as2_to_piper'
            or j.find('child').get('link') in ('piper_base_link', 'as2_assumed_mount_interface')],
        'missing_relative_meshes': [m['filename'] for m in meshes if not m['relative_path_exists']],
        'non_positive_definite_inertias': inertias, 'candidate_pose_limit_violations': outside})
print(json.dumps(results, indent=2))
