import numpy as np,base64,json
b=lambda a:base64.b64encode(np.ascontiguousarray(a).tobytes()).decode(); D={}
for k in ('rebot','vbc'):
    m=np.load('m_%s.npz'%k); t=np.round(m['t'].reshape(-1,3)*1e4).astype(np.int16); pal,ci=np.unique(np.round(m['c'],3),axis=0,return_inverse=True); ci=np.repeat(ci.ravel(),3)
    u,f=np.unique(np.c_[t,ci.astype(np.int16)],axis=0,return_inverse=True); f=f.ravel().astype(np.uint32); c=np.round(pal[u[:,3]]*255).astype(np.uint8)
    p=np.load(k+'.npz'); i=np.random.default_rng(1).choice(len(p['x']),12000,replace=False); x=p['x']; z=x[:,2]
    D[k]=dict(v=b(u[:,:3].astype(np.int16)),c=b(np.c_[c,np.full(len(c),255,np.uint8)]),f=b(f),g=b(np.round(x[i]*1e4).astype(np.int16)),a=b(np.round(np.c_[p['pitch'],p['yaw']][i]*1e4).astype(np.int16)),
        share=[round(float(((z>=a)&(z<h)).mean()*100),1) for a,h in ((-1,9),(-1,.15),(.15,.4),(.4,.7),(.7,9))]); print(k,'verts',len(u),'faces',len(f)//3,D[k]['share'])
open('page/data.js','w').write('// Robot meshes (reduced, standing pose) and 12,000 EE goals per robot drawn with each training code. Units: 0.1 mm, 1e-4 rad.\nconst DATA='+json.dumps(D)+';\n')
