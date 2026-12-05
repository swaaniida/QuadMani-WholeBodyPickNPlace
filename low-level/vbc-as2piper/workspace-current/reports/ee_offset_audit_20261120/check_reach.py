from pathlib import Path
import json,numpy as np,mujoco
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
m=mujoco.MjModel.from_xml_path(str(ROOT/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));d=mujoco.MjData(m)
arm=[m.joint('piper_joint'+str(i)) for i in range(1,7)];qa=[int(j.qposadr[0]) for j in arm];limits=np.array([m.jnt_range[int(j.id)] for j in arm]);d.qpos[2]=.3244069024246581;d.qpos[3:7]=[1,0,0,0]
for n in ['FL','FR','RL','RR']:
 for k,a in [('hip',0),('thigh',.8),('calf',-1.6)]:d.qpos[int(m.joint(n+'_'+k+'_joint').qposadr[0])]=a
mujoco.mj_forward(m,d);center=d.body('piper_base_link').xpos.copy();results=[]
for target in ['piper_flange_link','piper_umi_nominal_tcp']:
 def objective(q):
  d.qpos[qa]=[0,*q,0];mujoco.mj_forward(m,d);return -np.linalg.norm(d.body(target).xpos-center)
 fit=differential_evolution(objective,limits[1:5],seed=1,popsize=12,maxiter=150,tol=1e-9,polish=True);objective(fit.x)
 results.append({'target':target,'maximum_radial_distance_found_m':float(-fit.fun),'q_rad':[0,*fit.x.tolist(),0],'relative_xyz_m':(d.body(target).xpos-center).tolist(),'note':'Position-only numerical maximization within joint limits; no orientation, collision, torque or stability constraints. Radial distance is measured from actual piper_base_link.'})
result={'flange_to_TCP_offset_m':.0045+.183851719307,'results':results,'sampling_reference':'Current sphere radius is from a virtual center equal to actual arm base at nominal standing; height/roll/pitch movement changes its separation from actual arm base.'}
(OUT/'reach_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
