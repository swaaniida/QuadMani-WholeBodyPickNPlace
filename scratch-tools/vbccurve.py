import sys,json,numpy as np,builtins
sys.path.insert(0,'/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps')
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
import wandb.sdk.internal.datastore as _d
_d.open=lambda f,m="rb",*a,**k: builtins.open(f,"rb",*a,**k)
ds=DataStore(); ds.open_for_scan('/data/team/users/suhwan/vbc-legacy/low-level/legged_gym/envs/logs/wandb/run-20261026_192834-auh8t2og/run-auh8t2og.wandb'); R={}
while True:
    try: d=ds.scan_data()
    except Exception as e: print('stop',repr(e)[:60]); break
    if d is None: break
    r=pb.Record(); r.ParseFromString(d)
    if r.WhichOneof('record_type')=='history':
        it={(i.key or '/'.join(i.nested_key)):i.value_json for i in r.history.item}; s=int(json.loads(it.get('_step','-1')))
        for k,v in it.items():
            try: R.setdefault(k,{})[s]=float(json.loads(v))
            except Exception: pass
np.save(sys.argv[1],R,allow_pickle=True)
W=[1000,2000,3000,4000,5000,6000,8000,10000,10200,11000,12000,15000,20000,25000,30000,35000,40000,45000]
print('%-40s'%'',*['%6d'%w for w in W])
for k in sorted(R):
    if any(x in k for x in('Train/','noise','track','ang_vel','lin_vel','roll','pitch','base_height','walking','contact','hip','rew')):
        v=[np.mean([a for s,a in R[k].items() if w-100<=s<w] or [np.nan]) for w in W]; print('%-40s'%k[-40:],*['%6.3g'%x for x in v])
