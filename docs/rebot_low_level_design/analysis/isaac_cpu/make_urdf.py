"""Build a training-ready reBot URDF copy: base_link root, explicit fingers, rad/s velocities, simplified base collisions."""
import xml.etree.ElementTree as E,os,sys
P=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),*['..']*4))+'/'; src=P+'low-level/resources/robots/as2rebot/urdf/as2rebot_b601dm_thor_low_frame.urdf'
out=sys.argv[1]; t=E.parse(src); r=t.getroot(); base=os.path.dirname(src)
for m in r.iter('mesh'):
    f=m.get('filename').replace('package://',''); m.set('filename',os.path.normpath(os.path.join(base,f)))
for j in list(r.findall('joint')):
    if j.get('name')=='floating_base_joint': r.remove(j)
    if j.get('name') in ('rebot_end_joint','FL_foot_joint','FR_foot_joint','RL_foot_joint','RR_foot_joint'): j.set('dont_collapse','true')
    if j.find('mimic') is not None: j.remove(j.find('mimic'))
    if j.get('name','').startswith('rebot_joint'): j.find('limit').set('velocity','5.24' if j.find('limit').get('effort')=='27' else '20.9')
KEEP={'low_pack_side','low_camera_mount','low_adapter_rebot','rebot_base_link','base_link','low_buck_arm_15a'}
for l in list(r.findall('link')):
    n=l.get('name')
    if n=='world': r.remove(l); continue
    for v in l.findall('visual'): l.remove(v)
    leg=n[:2] in('FL','FR','RL','RR'); arm=n.startswith('rebot_') and n!='rebot_base_link'
    if not(leg or arm or n in KEEP):
        for c in l.findall('collision'): l.remove(c)
    if 'finger' in n:
        cs=l.findall('collision')
        for c in cs[2:]: l.remove(c)
    if n=='rebot_link4':  # simplified hull overlaps link6
        for c in l.findall('collision'): l.remove(c)
t.write(out)
