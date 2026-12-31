"""Lighter copies of the visual meshes (vertex clustering) for rendering only."""
import sys,os,re,numpy as np
from concurrent.futures import ProcessPoolExecutor
V=sys.argv[1]; s=open(V+'/robot.xml').read(); files=sorted(set(re.findall(r'<mesh [^>]*file="([^"]+)"',s)))
T=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')])
def one(a):
    i,f=a; b=open(f,'rb').read(); n=int(np.frombuffer(b[80:84],'<u4')[0])
    if len(b)!=84+50*n or n<4000: return f,f,n,n
    v=np.frombuffer(b[84:],T)['v'].astype(float); sz=np.ptp(v.reshape(-1,3),axis=0).max(); g=sz/60
    k=np.floor(v.reshape(-1,3)/g).astype(np.int64); _,inv=np.unique(k,axis=0,return_inverse=True); inv=inv.ravel(); c=np.stack([np.bincount(inv,v.reshape(-1,3)[:,j]) for j in range(3)],1)/np.bincount(inv)[:,None]
    t=inv.reshape(-1,3); t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]; _,u=np.unique(np.sort(t,1),axis=0,return_index=True); t=t[u]
    o=np.zeros(len(t),T); o['v']=c[t]; p=V+'/lite/%d_%s'%(i,os.path.basename(f)); open(p,'wb').write(b'\0'*80+np.uint32(len(t)).tobytes()+o.tobytes()); return f,p,n,len(t)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as e: R=list(e.map(one,enumerate(files)))
    for f,p,_,_ in R: s=s.replace('file="%s"'%f,'file="%s"'%p)
    open(V+'/robot_lite.xml','w').write(s); print('triangles',sum(r[2] for r in R),'->',sum(r[3] for r in R))
