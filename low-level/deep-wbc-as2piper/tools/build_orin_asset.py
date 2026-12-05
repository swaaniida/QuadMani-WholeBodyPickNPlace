"""Add a fixed Orin devkit proxy to an independent AS2+PiPER center asset."""
import hashlib
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'resources/robots/as2piper'
DEST = ROOT / 'as2piper/legged_gym/resources/robots/as2piper'
BASE_NAME = 'as2piper_center_umi.urdf'
OUT_NAME = 'as2piper_center_umi_orin64.urdf'

def build():
    DEST.mkdir(parents=True, exist_ok=True)
    mesh_dest = DEST / 'meshes'
    if not mesh_dest.exists():
        shutil.copytree(SOURCE / 'meshes', mesh_dest)
    urdf_dir = DEST / 'urdf'
    urdf_dir.mkdir(exist_ok=True)
    original = SOURCE / 'urdf/as2piper_umi_v7_mesh_seated_plate_only.urdf'
    baseline = urdf_dir / BASE_NAME
    if baseline.exists() and baseline.read_bytes() != original.read_bytes():
        raise RuntimeError('Baseline differs; refusing overwrite')
    if not baseline.exists():
        shutil.copyfile(original, baseline)
    root = ET.parse(baseline).getroot()
    root.append(ET.Comment('Orin complete on-robot devkit proxy; uniform-box inertia and provisional mounting, not mechanical validation.'))
    mass = 0.8725
    size = (0.110, 0.110, 0.07165)
    center = (-0.150, 0.0, 0.080 + size[2]/2)
    x,y,z = size
    inertia = (mass*(y*y+z*z)/12, mass*(x*x+z*z)/12, mass*(x*x+y*y)/12)
    link = ET.SubElement(root, 'link', name='jetson_agx_orin64_link')
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'origin', xyz='0 0 0', rpy='0 0 0')
    ET.SubElement(inertial, 'mass', value=str(mass))
    ET.SubElement(inertial, 'inertia', ixx=str(inertia[0]), iyy=str(inertia[1]), izz=str(inertia[2]), ixy='0', ixz='0', iyz='0')
    for kind in ('visual','collision'):
        element = ET.SubElement(link, kind)
        ET.SubElement(element, 'origin', xyz='0 0 0', rpy='0 0 0')
        geometry = ET.SubElement(element, 'geometry')
        ET.SubElement(geometry, 'box', size=' '.join(map(str,size)))
        if kind == 'visual':
            material = ET.SubElement(element, 'material', name='jetson_orin_gray')
            ET.SubElement(material, 'color', rgba='0.22 0.24 0.26 1')
    joint = ET.SubElement(root, 'joint', name='jetson_agx_orin64_fixed', type='fixed')
    ET.SubElement(joint, 'parent', link='base_link')
    ET.SubElement(joint, 'child', link='jetson_agx_orin64_link')
    ET.SubElement(joint, 'origin', xyz=' '.join(map(str,center)), rpy='0 0 0')
    output = urdf_dir / OUT_NAME
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    before = ET.parse(baseline).getroot()
    before_mass = sum(float(m.get('value')) for m in before.findall('link/inertial/mass'))
    log = {
        'baseline': str(baseline.relative_to(ROOT)), 'output': str(output.relative_to(ROOT)),
        'baseline_sha256': hashlib.sha256(baseline.read_bytes()).hexdigest(),
        'device': 'NVIDIA Jetson AGX Orin Developer Kit 64GB, complete on-robot unit',
        'dimensions_m': size, 'nominal_mass_kg': mass,
        'mass_status': 'NVIDIA staff devkit figure; exact 64GB unit should be weighed. External AC adapter/cables, added SSD and mounting hardware are not included.',
        'inertia_kg_m2': inertia, 'inertia_model': 'uniform solid cuboid, CoM at geometric center; not CAD/measured inertia',
        'center_xyz_in_as2_base_m': center, 'bottom_z_in_as2_base_m': 0.080,
        'mount_status': 'provisional placement only; support/fastener/cooling and connector clearances unverified',
        'plate_rear_clearance_m': 0.005, 'rear_mesh_overhang_m_approx': 0.030,
        'baseline_mass_kg': before_mass, 'combined_mass_kg': before_mass+mass,
        'movable_joints': len([j for j in root.findall('joint') if j.get('type')!='fixed']),
        'sources': {
            'dimensions_64gb_datasheet': 'https://cdn.sparkfun.com/assets/2/a/a/d/c/jetson-agx-orin-64gb-developer-kit-datasheet-web-us.pdf',
            'nominal_devkit_mass_staff_post': 'https://forums.developer.nvidia.com/t/jetson-orin-devkit-weight/242644/8'
        },
        'scope': 'New asset only; training config not connected. Existing robot links/joints unchanged.'
    }
    (ROOT / 'reports/orin64_asset.json').write_text(json.dumps(log,indent=2)+'\n')
    return log

if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
