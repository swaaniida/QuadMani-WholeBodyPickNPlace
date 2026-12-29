import sys
from as2rebot.run import *
cfg,t=configs(options('B0',dict(num_envs=400,terrain=sys.argv[1])),int(sys.argv[2])); 
if len(sys.argv)>3: cfg.terrain.num_rows,cfg.terrain.num_cols=int(sys.argv[3]),int(sys.argv[4])
if len(sys.argv)>5: cfg.terrain.trimesh_chunk=int(sys.argv[5])
e=make_env(cfg,int(sys.argv[2]),'cpu'); e.reset(); low=torch.zeros(400,dtype=torch.bool)
for i in range(25): e.step(torch.zeros(400,18)); low|=e.termination_reasons['height']
o=e.env_origins; tab=[[ '%d/%d'%(low[(o[:,0]==x)&(o[:,1]==y)].sum(),((o[:,0]==x)&(o[:,1]==y)).sum()) for y in o[:,1].unique()] for x in o[:,0].unique()]
print('OUT',sys.argv[1:],'fell',low.sum().item(),'verts',getattr(e.terrain,'vertices',np.zeros(0)).shape,'tris',getattr(e.terrain,'triangles',np.zeros(0)).shape)
print('OUT by y',[(int(y),round(low[o[:,1]==y].float().mean().item(),2)) for y in o[:,1].unique()]); print('OUT by x',[(int(x),round(low[o[:,0]==x].float().mean().item(),2)) for x in o[:,0].unique()])
