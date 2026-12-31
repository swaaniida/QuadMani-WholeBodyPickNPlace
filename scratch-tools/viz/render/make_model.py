"""Visual MuJoCo model of AS2 + reBot + Thor low frame from the design URDF (rendering only, no physics)."""
import mujoco,re,sys,os,xml.etree.ElementTree as E
U='/data/team/users/suhwan/vbc-as2piper/low-level/resources/robots/as2rebot/urdf/as2rebot_b601dm_thor_low_frame.urdf'; out=sys.argv[1]
t=E.parse(U); r=t.getroot()
for l in r.iter('link'):
    for c in l.findall('collision'): l.remove(c)
for m in r.iter('mesh'): m.set('filename',os.path.normpath(os.path.join(os.path.dirname(U),m.get('filename'))))
c=r.find('mujoco/compiler'); c.attrib.update(discardvisual='false',strippath='false',fusestatic='false',balanceinertia='true',boundmass='1e-4',boundinertia='1e-7')
t.write(out+'.urdf'); m=mujoco.MjModel.from_xml_path(out+'.urdf'); mujoco.mj_saveLastXML(out+'.xml',m)

s=open(out+'.xml').read(); i=s.index('<worldbody>')+len('<worldbody>')
s=s[:i]+'<light pos="1 -3 4" dir="-.2 .6 -1" directional="true" diffuse=".7 .7 .7" ambient=".35 .35 .35"/><geom name="floor" type="plane" size="30 30 .1" material="grid"/>'+s[i:]
s=s.replace('<asset>','<asset><texture name="grid" type="2d" builtin="checker" rgb1=".82 .85 .88" rgb2=".72 .76 .80" width="300" height="300"/><material name="grid" texture="grid" texrepeat="60 60"/><texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".9 .94 1" width="64" height="384"/>',1)
s=s.replace('<worldbody>','<visual><global offwidth="960" offheight="720"/></visual><worldbody>',1)
open(out+'.xml','w').write(s); m=mujoco.MjModel.from_xml_path(out+'.xml'); print('model',m.nbody,m.njnt,m.ngeom,[m.joint(j).name for j in range(m.njnt)])
