# usage: legs.sh NAME ... : fetch checkpoints from W&B policy_files if missing, sweep goal heights, print per-leg load
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; W=/data/team/users/suhwan/vbc-as2piper; N=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/g4/new; cd $N
sed "s/f.name.split('\/')\[-1\] in (.*): f/f.name.split('\/')[-1] in sys.argv[2:]: f/" $S/getb0.py > $S/getck.py
WANDB_DIR=/tmp PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps timeout 50 python3 $S/getck.py $S/ck1000/pf $(for n in "$@"; do find $S/ck1000/pf -name $n.pt | grep -q . || echo $n.pt; done) 2>&1 | grep -E Error
export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=$W/third_party/isaacgym/python TORCH_EXTENSIONS_DIR=$S/fz2/.torch_extensions
for d in /usr/local/cuda*/compat; do export LD_LIBRARY_PATH=$d:$LD_LIBRARY_PATH; done
export PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps:$N:$N/rsl_rl_local:$ISAACGYM_PYTHON
for n in "$@"; do f=$(find $S/ck1000/pf -name $n.pt | head -1); [ -n "$f" ] && [ ! -f $S/motion/npz/h_$n.npz ] && (timeout 100 python3 $S/motion/height.py $f $S/motion/npz/h_$n.npz > $S/motion/h_$n.txt 2>&1) & done; wait
python3 - $S/motion/npz "$@" <<'P'
import numpy as np,sys,os
P=sys.argv[1]; HS=[.05,.15,.25,.35,.5,.7,.9]
for n in sys.argv[2:]:
    f=P+'/h_%s.npz'%n
    if not os.path.exists(f): print('no',n); continue
    d=np.load(f); nd=len(d['dof']); x=d['x'][-200:]; print('==',n)
    for mode,off in (('stand',0),('walk.4',7)):
        for h in (0,2,4,6):
            z=x[:,(off+h)*4:(off+h+1)*4]; F=z[...,13+nd:17+nd]; e=np.linalg.norm(z[...,7+nd:10+nd]-z[...,10+nd:13+nd],axis=-1).mean()*1000
            print('  %-6s h%.2f pitch %6.1f roll %5.1f EE %4.0f mm | N FL FR RL RR %s contact%% %s | fell %d'%(mode,HS[h],z[...,-1].mean(),z[...,-2].mean(),e,np.round(F.mean((0,1))).astype(int).tolist(),((F>2).mean((0,1))*100).round().astype(int).tolist(),d['fell'][(off+h)*4:(off+h+1)*4].sum()))
P
