import mujoco,time,sys
m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m); mujoco.mj_forward(m,d); print('triangles',m.nmeshface)
r=mujoco.Renderer(m,480,640); c=mujoco.MjvCamera(); c.distance=1.55; c.lookat[:]=[0,0,.25]
for sh in (1,0):
    r.update_scene(d,c); r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=sh; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0; r.render(); t=time.time(); [r.render() for _ in range(3)]; print('shadow',sh,'s/frame',round((time.time()-t)/3,2))
f=sorted([(m.mesh_facenum[i],m.mesh(i).name) for i in range(m.nmesh)],reverse=True)[:14]; print(f)
