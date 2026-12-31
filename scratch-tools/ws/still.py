import os,sys,numpy as np
from OpenGL import GL as g, osmesa as o
from OpenGL.arrays import vbo
D={}
for k in ('rebot','vbc'):
    m=np.load('m_%s.npz'%k); p=np.load(k+'.npz'); rng=np.random.default_rng(0); i=rng.choice(len(p['x']),9000,replace=False); D[k]=(m['t'],m['c'],p['x'][i])
BOX={'rebot':[((-.202,-.112,.2494),(.348,.112,.4994)),((-.302,-.25,0),(.348,.25,.2494))],'vbc':[((-.5,-.2,0),(.4,.2,.65))]}
W,H=900,700; buf=(g.GLubyte*(W*H*4))(); ctx=o.OSMesaCreateContextExt(o.OSMESA_RGBA,24,0,0,None); o.OSMesaMakeCurrent(ctx,buf,g.GL_UNSIGNED_BYTE,W,H)
def persp(f):
    a=1/np.tan(np.radians(f)/2); n,r=.05,30; return np.array([[a*H/W,0,0,0],[0,a,0,0],[0,0,(r+n)/(n-r),2*r*n/(n-r)],[0,0,-1,0]],'f4').T
def look(e,c,up):
    e,c,up=(np.array(v,float) for v in (e,c,up)); f=c-e; f/=np.linalg.norm(f); s=np.cross(f,up); s/=np.linalg.norm(s); q=np.cross(s,f); M=np.eye(4); M[:3,:3]=[s,q,-f]; M[:3,3]=-M[:3,:3]@e; return M.astype('f4').T
def view(k,eye,at,fov,up=(0,0,1)):
    t,c,x=D[k]; g.glViewport(0,0,W,H); g.glClearColor(1,1,1,1); g.glClear(g.GL_COLOR_BUFFER_BIT|g.GL_DEPTH_BUFFER_BIT); g.glEnable(g.GL_DEPTH_TEST)
    g.glMatrixMode(g.GL_PROJECTION); g.glLoadIdentity(); g.glMultMatrixf(persp(fov)); g.glMatrixMode(g.GL_MODELVIEW); g.glLoadIdentity(); g.glMultMatrixf(look(eye,at,up))
    g.glColor3f(.86,.89,.92); g.glBegin(g.GL_LINES)
    for a in np.arange(-1,1.6,.1):
        g.glVertex3f(a,-1.2,0); g.glVertex3f(a,1.2,0)
    for a in np.arange(-1.2,1.21,.1): g.glVertex3f(-1,a,0); g.glVertex3f(1.5,a,0)
    g.glEnd()
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9; s=.45+.55*np.abs(n@(np.array([.4,-.6,.7])/1.005)); col=np.repeat((np.clip(c*.85+.1,0,1)*s[:,None])[:,None],3,1).astype('f4').reshape(-1,3); v=t.reshape(-1,3).astype('f4')
    g.glEnableClientState(g.GL_VERTEX_ARRAY); g.glEnableClientState(g.GL_COLOR_ARRAY); g.glVertexPointer(3,g.GL_FLOAT,0,v); g.glColorPointer(3,g.GL_FLOAT,0,col); g.glDrawArrays(g.GL_TRIANGLES,0,len(v))
    pc=np.where((x[:,2]<.15)[:,None],np.array([[1,.42,.05]]),np.array([[.12,.52,.85]])).astype('f4'); q=x.astype('f4'); g.glPointSize(3); g.glVertexPointer(3,g.GL_FLOAT,0,q); g.glColorPointer(3,g.GL_FLOAT,0,pc); g.glDrawArrays(g.GL_POINTS,0,len(q)); g.glDisableClientState(g.GL_COLOR_ARRAY); g.glDisableClientState(g.GL_VERTEX_ARRAY)
    g.glColor3f(.8,.1,.15); g.glLineWidth(2); g.glBegin(g.GL_LINES)
    for lo,hi in BOX[k]:
        P=[[(lo,hi)[(b>>a)&1][a] for a in range(3)] for b in range(8)]
        for i in range(8):
            for a in range(3):
                if not i>>a&1: g.glVertex3f(*P[i]); g.glVertex3f(*P[i|1<<a])
    g.glEnd(); g.glFinish(); return np.frombuffer(buf,np.uint8).reshape(H,W,4)[::-1,:,:3].copy()
from PIL import Image
R=[np.hstack([view(k,e,a,f,up) for e,a,f,up in (((2.1,-2.4,1.5),(.3,0,.45),34,(0,0,1)),((.35,-3.6,.6),(.35,0,.6),30,(0,0,1)),((.35,0,4),(.35,0,0),32,(1,0,0)))]) for k in ('rebot','vbc')]
Image.fromarray(np.vstack(R)).resize((1620,840)).save('still.png')
