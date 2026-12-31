import mujoco,sys,re,os,numpy as np,xml.etree.ElementTree as E
def load(p,keep):
    t=E.parse(p); r=t.getroot()
    for l in r.iter('link'):
        for k in ('visual','collision'):
            for c in l.findall(k): l.remove(c)
    for x in r.findall('mujoco'): r.remove(x)
    x=E.SubElement(r,'mujoco'); E.SubElement(x,'compiler',fusestatic='false',balanceinertia='true',boundmass='1e-6',boundinertia='1e-9'); q=sys.argv[1]+'/com_tmp.urdf'; t.write(q); return mujoco.MjModel.from_xml_path(q)
for name,p,arm in (('reBot','low-level-as2rebot/resources/robots/as2rebot/urdf/as2rebot_training.urdf',None),('PiPER',sys.argv[2],None)):
    m=load(p,0); d=mujoco.MjData(m); names=[m.joint(j).name for j in range(m.njnt)]
    leg={'hip':0.,'thigh':.8,'calf':-1.6}
    def pose(a):
        for j,n in enumerate(names):
            v=0.
            for k in leg:
                if k in n: v=leg[k]
            if n in a: v=a[n]
            d.qpos[m.jnt_qposadr[j]]=v
        mujoco.mj_forward(m,d); return (m.body_mass[:,None]*d.xipos).sum(0)/m.body_mass.sum()
    print('==',name,'mass %.2f'%m.body_mass.sum(),'COM at leg default, arm 0:',(pose({})*1e3).round(1),'mm')
    armb=[b for b in range(m.nbody) if not re.search('FL_|FR_|RL_|RR_',m.body(b).name)]
    print('  off-centre bodies (y mm, kg, moment g*m):',[(m.body(b).name,round(d.xipos[b][1]*1e3,1),round(m.body_mass[b],3),round(d.xipos[b][1]*m.body_mass[b]*1e3,1)) for b in armb if abs(d.xipos[b][1]*m.body_mass[b])>1e-3])
    for l in ('hip','thigh','calf','foot'):
        q=[[b for b in range(m.nbody) if m.body(b).name.startswith(c+'_'+l)] for c in ('FL','FR','RL','RR')]
        print('  ',l,[(round(m.body_mass[b[0]],4),(d.xipos[b[0]]*1e3).round(1).tolist()) for b in q if b])
    J=[j for j in range(m.njnt)]; print('  leg limits',[(names[j],m.jnt_range[j].round(2).tolist()) for j in J if 'hip' in names[j]])
