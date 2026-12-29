import sys; sys.path.insert(0,'/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis')
import hw; from hw import *
import mujoco,re
B1='/data/team/users/suhwan/vbc-legacy/low-level/resources/robots/b1z1/urdf/b1z1.urdf'
_t=open(B1).read(); _t=re.sub(r'(xyz|rpy)="([^"]*)"',lambda k:'%s="%s"'%(k.group(1),' '.join(k.group(2).replace(',',' ').replace('>','').split())),_t)
import os
_b=os.path.dirname(B1); _t=re.sub(r'filename="([^"]+)"',lambda k:'filename="%s"'%os.path.normpath(os.path.join(_b,k.group(1).replace('package://',''))),_t)
_t=re.sub(r'<(visual|collision)>.*?</\1>','',_t,flags=re.S)
open('b1z1_tmp.urdf','w').write(_t); B1=os.path.abspath('b1z1_tmp.urdf')
def an(nm,u,legq,home,armj,ab,tcp,h):
    mm,dd=load(u); fr=[j for j in range(mm.njnt) if mm.jnt_type[j]==0]
    if fr: dd.qpos[mm.jnt_qposadr[fr[0]]+3]=1
    for l in('FL','FR','RL','RR'):
        for n,v in zip(('hip','thigh','calf'),legq):
            dd.qpos[qa(mm,l+'_'+n+'_joint')]=v*(-1 if n=='hip' and l[1]=='R' else 1)
    for j,v in zip(armj,home): dd.qpos[qa(mm,j)]=v
    mujoco.mj_kinematics(mm,dd); mujoco.mj_comPos(mm,dd)
    names=[mujoco.mj_id2name(mm,1,b) or '' for b in range(mm.nbody)]
    M=mm.body_mass.sum(); c=(mm.body_mass[:,None]*dd.xipos).sum(0)/M
    ft=np.array([dd.xpos[bid(mm,l+'_foot')] if bid(mm,l+'_foot')>0 else dd.xpos[bid(mm,l+'_calf')]+dd.xmat[bid(mm,l+'_calf')].reshape(3,3)@np.array([0,0,-.35]) for l in('FL','FR','RL','RR')])
    xf,xr=ft[:2,0].mean(),ft[2:,0].mean(); fs=(c[0]-xr)/(xf-xr); hx=dd.xpos[bid(mm,'FL_hip')][0]
    a=dd.xpos[bid(mm,ab)]; t=dd.xpos[bid(mm,tcp)]
    N=np.array([fs/2,fs/2,(1-fs)/2,(1-fs)/2])*M*9.81; ts=[]
    for k,l in enumerate(('FL','FR','RL','RR')):
        ts.append([abs(np.cross(ft[k]-dd.xpos[bid(mm,l+'_'+n)],[0,0,N[k]])@(dd.xmat[bid(mm,l+'_'+n)].reshape(3,3)@mm.jnt_axis[jid(mm,l+'_'+n+'_joint')])) for n in('hip','thigh','calf')])
    armm=sum(mm.body_mass[b] for b in range(mm.nbody) if any(names[b].startswith(p) for p in('piper','rebot','z1','link0','gripper','ee_')))
    print('%-6s M %.1f arm-links %.2f | hip x %.3f feet x %.3f/%.3f | arm base x %.3f z %.3f => %.0f%% of hip x, %.0f mm %s front feet | COM x %+.3f (%.0f%% of half stance) front share %.1f%% | foot N %s trot/foot %.0f | static tau %s | TCP home x %.2f z(world) %.2f'%(nm,M,armm,hx,xf,xr,a[0],a[2],100*a[0]/hx,1e3*abs(a[0]-xf),'ahead of' if a[0]>xf else 'behind',c[0],100*c[0]/xf,100*fs,N.round(0),M*9.81/2,np.max(ts,0).round(2),t[0],t[2]+h))
    return np.max(ts,0)
t1=an('B1Z1',B1,(.2,.8,-1.5),(0,1.48,-.63,-.84,0,1.57),['z1_waist','z1_shoulder','z1_elbow','z1_wrist_angle','z1_forearm_roll','z1_wrist_rotate'],'link00' if False else 'link01','ee_gripper_link',.516)
t2=an('PiPER',OLD,(0,.8,-1.6),(0,1.1,-.55,0,0,0),['piper_joint%d'%i for i in range(1,7)],'piper_base_link' if False else 'piper_link1','piper_umi_nominal_tcp',.3244)
t3=an('reBot',U,(0,.8,-1.6),(0,-1.402,-.666,-.642,0,0),AJ,'rebot_link1','rebot_end_link',.3244)
for n,t in(('B1Z1',t1),('PiPER',t2),('reBot',t3)): print(n,'sag at Kp80 (rad)',(t/80).round(3),'formula kp',np.maximum(80,t/.12).round(1))
