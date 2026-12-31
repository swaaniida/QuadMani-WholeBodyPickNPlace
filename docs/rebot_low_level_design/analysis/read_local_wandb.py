import sys,json,numpy as np
sys.path.insert(0,'/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps')
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
import glob, builtins
import wandb.sdk.internal.datastore as _d
_d.open=lambda f,m="rb",*a,**k: builtins.open(f,"rb",*a,**k)
fs={'plateC_orig':'low-level-as2piper/logs/as2piper-low/plate_only_C_original_20261028/wandb/run-*/*.wandb','y8d13d8o':'wandb/run-20261028_175420-y8d13d8o/*.wandb','hw_vbcsampler':'low-level-as2piper-hw/logs/as2piper-low/*/wandb/run-*/*.wandb','200N':'low-level-as2piper-head-orin-nocontact/experiments/contact_force_ablation/runs/*0.18m/wandb/run-*/*.wandb','70N':'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation/runs/*133137Z/wandb/run-*/*.wandb'}
keys=['Train/mean_reward','Train/mean_arm_reward','Train/mean_episode_length','Policy/leg_mean_noise_std','Loss/value_function','Loss/hist_latent_loss','Loss/priv_reg_loss','Episode_metric/metric_tracking_ee_world','Episode_rew/rew_tracking_ee_world','Episode_rew/rew_tracking_lin_vel_max','Episode_rew/rew_tracking_lin_vel','Episode_rew/rew_tracking_ang_vel','Episode_rew/rew_walking_dof','Episode_rew/rew_stand_still','Episode_rew/rew_feet_height','Episode_rew/rew_base_height','Episode_rew/rew_work','Episode_rew/rew_feet_contact_forces','Episode_rew/rew_collision','Perf/total_fps']
for n,g in fs.items():
    f=glob.glob(g)[0]; ds=DataStore(); ds.open_for_scan(f); H={k:{} for k in keys}; info=None;cnt=0
    while True:
        try: d=ds.scan_data()
        except Exception as e: print('scan stop',repr(e)[:80]); break
        if d is None: break
        r=pb.Record(); r.ParseFromString(d); t=r.WhichOneof('record_type')
        if t=='run': info=(r.run.entity,r.run.project,r.run.run_id,r.run.display_name)
        if t=='history':
            it={(i.key or '/'.join(i.nested_key)):i.value_json for i in r.history.item}
            s=int(json.loads(it.get('_step','-1'))) ;cnt+=1
            for k in keys:
                if k in it:
                    try:H[k][s]=float(json.loads(it[k]))
                    except: pass
    print('\n=====',n,info,'rows',cnt)
    m=max([max(v) for v in H.values() if v] or [0]); print('max step',m)
    W=[w for w in (100,500,1000,2000,3000,5000,7000,10000,15000,20000,28000,36000,45000) if w<=m+2]
    print('%-42s'%'',*['%8d'%w for w in W])
    for k in keys:
        if H[k]: print('%-42s'%k,*['%8.3f'%np.mean([v for s,v in H[k].items() if w-100<=s<w] or [np.nan]) for w in W])
