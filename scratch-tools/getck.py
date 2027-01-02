import glob,os,sys,zipfile      # a complete copy that is already here is kept: another evaluation may be reading it
_have=[f for f in glob.glob(os.path.join(sys.argv[1],'**',sys.argv[2]),recursive=True) if zipfile.is_zipfile(f)]
if _have: print('have',_have[0]); sys.exit(0)
import wandb,sys
r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low') if r.name=='policy_files'][0]
for f in r.files():
    if f.name.split('/')[-1] in sys.argv[2:]: f.download(root=sys.argv[1],replace=True)
