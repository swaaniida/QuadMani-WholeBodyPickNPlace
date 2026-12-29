"""Build the training URDF from the as-designed AS2 + reBot + Thor low-frame URDF. The source file is only read.

base_link root, no mimic joints, rad/s velocity limits, simplified base collisions, relative mesh paths.
"""
import os, shutil
import xml.etree.ElementTree as E
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, '../low-level/resources/robots/as2rebot/urdf/as2rebot_b601dm_thor_low_frame.urdf')
OUT = os.path.join(ROOT, 'resources/robots/as2rebot/urdf/as2rebot_training.urdf')
MESH = os.path.join(ROOT, 'resources/robots/as2rebot/meshes')
KEEP = {'low_pack_side', 'low_camera_mount', 'low_adapter_rebot', 'rebot_base_link', 'base_link', 'low_buck_arm_15a'}
FIXED = ('rebot_end_joint', 'FL_foot_joint', 'FR_foot_joint', 'RL_foot_joint', 'RR_foot_joint')

def main():
    tree = E.parse(SRC); robot = tree.getroot()
    for joint in list(robot.findall('joint')):
        name = joint.get('name')
        if name == 'floating_base_joint':
            robot.remove(joint); continue
        if name in FIXED: joint.set('dont_collapse', 'true')
        if joint.find('mimic') is not None: joint.remove(joint.find('mimic'))
        if name.startswith('rebot_joint'):
            # 50/200 in the vendor URDF are rpm values: 50 rpm = 5.24, 200 rpm = 20.9 rad/s.
            limit = joint.find('limit'); limit.set('velocity', '5.24' if limit.get('effort') == '27' else '20.9')
    for link in list(robot.findall('link')):
        name = link.get('name')
        if name == 'world':
            robot.remove(link); continue
        for visual in link.findall('visual'): link.remove(visual)
        shapes = link.findall('collision')
        leg = name[:2] in ('FL', 'FR', 'RL', 'RR'); arm = name.startswith('rebot_') and name != 'rebot_base_link'
        # link4's convex hull overlaps link6 at every pose and reports false self-contact.
        if not (leg or arm or name in KEEP) or name == 'rebot_link4':
            for shape in shapes: link.remove(shape)
        elif 'finger' in name:
            for shape in shapes[2:]: link.remove(shape)
    os.makedirs(MESH, exist_ok=True)
    for mesh in robot.iter('mesh'):
        source = os.path.normpath(os.path.join(os.path.dirname(SRC), mesh.get('filename').replace('package://', '')))
        shutil.copyfile(source, os.path.join(MESH, os.path.basename(source)))
        mesh.set('filename', '../meshes/' + os.path.basename(source))
    tree.write(OUT); print('written', os.path.relpath(OUT, ROOT), 'meshes', len(os.listdir(MESH)))
if __name__ == '__main__': main()
