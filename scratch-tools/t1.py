p='tests/test_hardware.py'; s=open(p).read()
a="    old = build(4, arm_ik='gravity'); assert abs(float(env.arm_masses.sum() - old.arm_masses.sum()) - .102) < 1e-3, 'camera mass'\n"; assert a in s
s=s.replace(a,"""    links = {l.get('name'): float(l.find('inertial/mass').get('value')) for l in XML.parse(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).getroot().findall('link') if l.find('inertial') is not None}
    arm = sum(m for name, m in links.items() if name.startswith('rebot_') and name != 'rebot_base_link'); assert links['rebot_wrist_camera'] == .102 and abs(float(env.arm_masses.sum()) - arm) < 1e-3, (env.arm_masses.sum(), arm)
""")
s=s.replace("import sys\n","import sys, xml.etree.ElementTree as XML\n",1).replace("from as2rebot.configs import configs, options\n","from as2rebot.configs import configs, options\nfrom legged_gym import LEGGED_GYM_ROOT_DIR\n")
open(p,'w').write(s)
