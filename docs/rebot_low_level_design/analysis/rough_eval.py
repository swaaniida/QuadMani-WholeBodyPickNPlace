"""Standard evaluation on rough ground only (no flat tiles). usage: rough_eval.py MAX_BUMP_M [run.py evaluate arguments]. Same bumps as in training at 0.06."""
import sys
h=float(sys.argv.pop(1))
import as2rebot.run as run, as2rebot.evaluate as ev
base=ev.configs
def configs(*a,**k):
    env,train=base(*a,**k); env.terrain.flat_fraction=0.; env.terrain.height=[0.,h]; print('ROUGH',env.terrain.mesh_type,env.terrain.height,'flat',env.terrain.flat_fraction); return env,train
ev.configs=configs
make=run.make_env
def make_env(*a,**k):
    e=make(*a,**k); z=e.terrain.heightsamples if hasattr(e.terrain,'heightsamples') else e.terrain.height_field_raw
    z=z*e.cfg.terrain.vertical_scale; print('HEIGHT mm: std %.1f min %.1f max %.1f'%(z.std()*1000,z.min()*1000,z.max()*1000)); return e
run.make_env=make_env
run.main()
