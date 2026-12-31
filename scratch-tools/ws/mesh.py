"""Bake each robot at its nominal standing pose into light coloured triangle sets (base XY at 0, ground z=0). usage: mesh.py vbc|rebot out.npz"""
import sys,re,numpy as np,xml.etree.ElementTree as ET
which,out=sys.argv[1:3]; S=sys.argv[3]; W=sys.argv[4]; tris=[]; cols=[]
def cluster(v,g):   # v: n,3,3 -> welded verts, faces
    k=np.floor(v.reshape(-1,3)/g).astype(np.int64); _,inv=np.unique(k,axis=0,return_inverse=True); inv=inv.ravel(); n=np.bincount(inv)
    c=np.stack([np.bincount(inv,v.reshape(-1,3)[:,j]) for j in range(3)],1)/n[:,None]; t=inv.reshape(-1,3); t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
    if not len(t): return np.zeros((0,3,3))
    _,u=np.unique(np.sort(t,1),axis=0,return_index=True); return c[t[u]]
G=.0075 if which=='vbc' else .0055
if which=='rebot':
    import mujoco
    m=mujoco.MjModel.from_xml_path(S+'/viz/robot_lite.xml'); d=mujoco.MjData(m); d.qpos[:]=0; d.qpos[2]=.3244069; d.qpos[3]=1
    q={**{l+'_'+j+'_joint':a for l in ('FL','FR','RL','RR') for j,a in zip(('hip','thigh','calf'),(0,.8,-1.6))},**{'rebot_joint%d'%i:a for i,a in enumerate([0,-1.402,-.666,-.642,0,0],1)},'rebot_finger_left':.045,'rebot_finger_right':-.045}
    for n,a in q.items(): d.qpos[m.joint(n).qposadr[0]]=a
    mujoco.mj_forward(m,d); print('arm base',d.body('rebot_link1').xpos if 'rebot_link1' in [m.body(i).name for i in range(m.nbody)] else [m.body(i).name for i in range(m.nbody)])
    for g in range(m.ngeom):
        if m.geom_type[g]==7:
            i=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]; f=m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i]+m.mesh_facenum[i]]
            t=(v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[f]
        elif m.geom_type[g]==6:
            s=m.geom_size[g]; c=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*s; f=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
            t=(c@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[f]; tris.append(t); cols.append(np.repeat(m.geom_rgba[g][None,:3],len(t),0)); continue
        else:
            if m.geom(g).name!='floor': print('skipped geom type',m.geom_type[g],m.geom(g).name)
            continue
        t=cluster(t,G); tris.append(t); cols.append(np.repeat(m.geom_rgba[g][None,:3],len(t),0))
else:
    R=W+'/low-level/resources/robots/b1z1/'; N={'c':'http://www.collada.org/2005/11/COLLADASchema'}
    def dae(p):
        r=ET.parse(p).getroot(); mats={}; eff={}
        for e in r.iterfind('.//c:library_effects/c:effect',N):
            c=e.find('.//c:diffuse/c:color',N); eff[e.get('id')]=[float(v) for v in c.text.split()][:3] if c is not None else [.6,.6,.6]
        for e in r.iterfind('.//c:library_materials/c:material',N): mats[e.get('id')]=eff.get(e.find('c:instance_effect',N).get('url')[1:],[.6,.6,.6])
        geo={}
        for e in r.iterfind('.//c:library_geometries/c:geometry',N):
            src={s.get('id'):s for s in e.iterfind('.//c:source',N)}; vs=e.find('.//c:vertices',N); pid=[i.get('source')[1:] for i in vs.iterfind('c:input',N) if i.get('semantic')=='POSITION'][0]
            v=np.array(src[pid].find('c:float_array',N).text.split(),float).reshape(-1,3); L=[]
            for t in list(e.iterfind('.//c:triangles',N))+list(e.iterfind('.//c:polylist',N)):
                k=max(int(i.get('offset')) for i in t.iterfind('c:input',N))+1; o=[int(i.get('offset')) for i in t.iterfind('c:input',N) if i.get('semantic')=='VERTEX'][0]
                L.append((v[np.array(t.find('c:p',N).text.split(),int).reshape(-1,3,k)[:,:,o]],t.get('material')))
            geo[e.get('id')]=L
        res=[]
        def node(n,M):
            for x in n:
                tag=x.tag.split('}')[1]
                if tag=='matrix': M=M@np.array(x.text.split(),float).reshape(4,4)
                if tag=='translate': A=np.eye(4); A[:3,3]=[float(v) for v in x.text.split()]; M=M@A
                if tag=='scale': M=M@np.diag([float(v) for v in x.text.split()]+[1])
                if tag=='rotate':
                    a=np.array(x.text.split(),float); A=np.eye(4); A[:3,:3]=rot(a[:3],np.radians(a[3])); M=M@A
            for x in n:
                tag=x.tag.split('}')[1]
                if tag=='node': node(x,M)
                if tag=='instance_geometry':
                    bind={b.get('symbol'):b.get('target')[1:] for b in x.iterfind('.//c:instance_material',N)}
                    for t,mt in geo[x.get('url')[1:]]: res.append((t@M[:3,:3].T+M[:3,3],mats.get(bind.get(mt,mt),[.6,.6,.6])))
        for n in r.iterfind('.//c:visual_scene/c:node',N): node(n,np.eye(4))
        return res,r.find('.//c:up_axis',N).text
    def rot(a,t):
        a=np.asarray(a,float); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
    nums=lambda s:[float(v) for v in re.findall(r'[-+.\deE]+',s)]   # the VBC URDF has a stray '>>'
    def org(e):
        M=np.eye(4)
        if e is not None:
            r,p,y=nums(e.get('rpy','0 0 0')); M[:3,:3]=rot([0,0,1],y)@rot([0,1,0],p)@rot([1,0,0],r); M[:3,3]=nums(e.get('xyz','0 0 0'))
        return M
    r=ET.parse(R+'urdf/b1z1.urdf').getroot(); J={}
    for j in r.iterfind('joint'): J.setdefault(j.find('parent').get('link'),[]).append(j)
    q={**{l+'_hip_joint':(.2 if l[1]=='L' else -.2) for l in ('FL','FR','RL','RR')},**{l+'_thigh_joint':.679 for l in ('FL','FR','RL','RR')},**{l+'_calf_joint':-1.358 for l in ('FL','FR','RL','RR')},'z1_waist':0,'z1_shoulder':1.48,'z1_elbow':-.63,'z1_wrist_angle':-.84,'z1_forearm_roll':0,'z1_wrist_rotate':1.57,'z1_jointGripper':-.785}
    link={l.get('name'):l for l in r.iterfind('link')}; root=(set(link)-{j.find('child').get('link') for j in r.iterfind('joint')}).pop(); cache={}; pos={}
    def go(n,M):
        pos[n]=M[:3,3]
        for v in link[n].iterfind('visual'):
            me=v.find('geometry/mesh')
            if me is None: continue
            f=me.get('filename').split('/')[-1]
            if f not in cache: cache[f]=dae(R+'meshes/'+f)
            A=M@org(v.find('origin')); parts,up=cache[f]; sc=np.array([float(x) for x in me.get('scale','1 1 1').split()])
            for t,c in parts: t=cluster((t*sc)@A[:3,:3].T+A[:3,3],G); tris.append(t); cols.append(np.repeat(np.array(c)[None],len(t),0))
        for j in J.get(n,[]):
            A=M@org(j.find('origin')); a=q.get(j.get('name'),0.)
            if j.get('type') in ('revolute','continuous'): B=np.eye(4); B[:3,:3]=rot([float(x) for x in j.find('axis').get('xyz').split()],a); A=A@B
            go(j.find('child').get('link'),A)
    go(root,np.eye(4)); b=pos.get('base',pos[root]); feet=min(p[2] for n,p in pos.items() if 'foot' in n); print('root',root,'base',b,'feet z',feet,'arm',{n:np.round(p,3).tolist() for n,p in pos.items() if 'z1' in n.lower() or 'link0' in n.lower()})
    for t in tris: t-=[b[0],b[1],b[2]-.55]
tris=np.concatenate(tris); cols=np.concatenate(cols); print(which,'triangles',len(tris),'lo',tris.min((0,1)).round(3),'hi',tris.max((0,1)).round(3)); np.savez(out,t=tris.astype('f4'),c=cols.astype('f4'))
