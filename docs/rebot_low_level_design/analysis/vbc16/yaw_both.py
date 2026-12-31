#!/usr/bin/env python3
"""16 VBC items for reBot checkpoints, with the yaw items measured for left and right turns (CPU only).

  python3 yaw_both.py WORK CKPT [CKPT ...] [--delay 1] [--fric 0] [--seeds 1 2 3] [--jobs 3] [--arm vbc] [--no-native] [--score-only]

WORK is any writable folder outside the repository and vbc-legacy. It receives the code copy, build cache, logs and npz files.
Conditions and pass rules come unchanged from vt2.py, an.py and report2.py in this folder. Only turn_-0.6 and forward_turn_-0.6 are added.
  +0.6 = the five walking conditions of the existing test. -0.6 = the same five with both turns reversed.
  both = sqrt((plus^2 + minus^2)/2) for each evaluation seed, so turning keeps its share of 2 conditions in 5.
The other 14 items use the +0.6 conditions only and stay comparable with hw2c_vs_vbc.md."""
import argparse, concurrent.futures as cf, glob, os, shutil, subprocess, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'../../../..')); SRC=os.path.join(REPO,'low-level-as2rebot'); IG=os.path.join(REPO,'third_party/isaacgym/python')
COM=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']; NEG={'turn_-0.6':'turn_0.6','forward_turn_-0.6':'forward_turn'}
COM_OLD="'forward_turn':(.4,.6)}"; COM_NEW="'forward_turn':(.4,.6),'turn_-0.6':(0.,-.6),'forward_turn_-0.6':(.4,-.6)}"
def once(s,a,b): assert s.count(a)==1,(s.count(a),a); return s.replace(a,b)

# ---------- scoring ----------
_g={'np':np}; exec(open(os.path.join(HERE,'an.py')).read().split('runs=defaultdict')[0].split('import numpy as np, glob, sys, re, json')[1],_g); met,ma=_g['met'],_g['ma']
def view(d,sign):
    """the six conditions of the existing test; sign -1 swaps in the reversed turns under the original names"""
    c=d['case'].astype('U20'); k=np.array([(q in COM and (sign>0 or q not in NEG.values())) or (sign<0 and q in NEG) for q in c]); o={q:d[q] for q in ('lo','hi','mass')}
    o.update(x=d['x'][:,k],fell=d['fell'][k],goal=d['goal'][k],case=np.array([NEG.get(q,q) for q in c[k]])); return o
def yaw(files):
    """per evaluation seed: array [seed][plus,minus,both][rmse air, rmse floor, 0.5 s air, 0.5 s floor], and turning ratio [seed][plus,minus][in place air, floor, forward air, floor]"""
    Y=[];T=[]
    for f in files:
        d=np.load(f); y=[];t=[]
        for s in (1,-1):
            v=view(d,s); fl=v['goal']>=4; w=v['case']!='stand'; m=[met(v['x'][:,w&(fl==k)],v['fell'][w&(fl==k)],v['lo'],v['hi']) for k in (0,1)]; y.append([m[0]['wrmse'],m[1]['wrmse'],m[0]['wrmse_ma'],m[1]['wrmse_ma']])
            t.append([float((v['x'][:,(v['case']==c)&(fl==k)&~v['fell'],1]).mean()/(.6*s)) for c in ('turn_0.6','forward_turn') for k in (0,1)])
        Y.append(y+[list(np.sqrt((np.square(y[0])+np.square(y[1]))/2))]); T.append(t)
    return np.array(Y),np.array(T)
def items(fixed,native):
    """the 16 rows of report2.py on the +0.6 conditions"""
    src=open(os.path.join(HERE,'report2.py')).read(); g=dict(_g); data={'fixed':[view(np.load(f),1) for f in fixed],'native':[np.load(f) for f in native]}
    g.update(COM=COM,load=lambda n,mode,arm:data[mode]); one=src[src.index('def one('):src.index('D={}')]
    exec(once(one,"    ds=load(n,'native',arm); ","    ds=load(n,'native',arm)\n    if not ds: return o\n    "),g); exec(src[src.index('mc=lambda'):src.index('fmt=lambda')],g); return g['one']('x',None),g['rows']
def report(label,fixed,native):
    o,rows=items(fixed,native); Y,T=yaw(fixed); m=Y.mean(0); n=[0,0,0]; f=lambda v,d,u:' / '.join('%.*f'%(d,z+0.) for z in v)+u
    print('\n## %s (fixed %d, random %d evaluation seeds)\n| item | target | value |\n|---|---|---|'%(label,len(fixed),len(native)))
    for name,tg,fn,ok,d,u in rows:
        if 'yaw RMSE' in name:
            j=2 if '0.5' in name else 0; q=[[round(float(z),d) for z in m[i][j:j+2]] for i in range(3)]; g=[all(ok(z)) for z in q]; n[0]+=g[0]; n[1]+=g[2]; n[2]+=1
            print('| %s | %s | +0.6 %s%s, -0.6 %s, **both %s%s** |'%(name,tg,'' if g[0] else 'X ',f(q[0],d,u),f(q[1],d,u),'' if g[2] else 'X ',f(q[2],d,u))); continue
        try: v=[round(float(z),d) for z in fn(o)]
        except KeyError: print('| %s | %s | - |'%(name,tg)); continue
        g=all(ok(v)); n[0]+=g; n[1]+=g; n[2]+=1; print('| %s | %s | %s%s |'%(name,tg,'' if g else 'X ',f(v,d,u)))
    print('passed: %d/%d with +0.6 only (existing rule), %d/%d with both turns'%(n[0],n[2],n[1],n[2]))
    print('spread of both over evaluation seeds (max-min): rmse %.3f / %.3f, 0.5 s %.3f / %.3f'%tuple(np.ptp(Y[:,2],0)))
    print('turning ratio air / floor: in place +%.2f / %.2f, -%.2f / %.2f; at 0.4 m/s +%.2f / %.2f, -%.2f / %.2f'%tuple(T.mean(0)[[0,0,1,1,0,0,1,1],[0,1,0,1,2,3,2,3]]))

# ---------- running ----------
def prepare(W):
    for q in ('bin','out','log','ext'): os.makedirs(os.path.join(W,q),exist_ok=True)
    C=os.path.join(W,'code')
    if not os.path.isdir(C): shutil.copytree(SRC,C+'.part',ignore=shutil.ignore_patterns('__pycache__','.*','checkpoints','runs','tests','tools','*.tar.gz','*.pt')); os.rename(C+'.part',C)
    s=open(os.path.join(HERE,'vt2.py')).read(); s=once(s,COM_OLD,COM_NEW); s=once(s,"assert '/scratchpad/' in legged_gym.__file__ and '/scratchpad/' in rsl_rl.__file__","assert all(q.__file__.startswith(%r) for q in (legged_gym,rsl_rl))"%(C+'/'))
    open(os.path.join(W,'bin/vt2_both.py'),'w').write(s)
    e=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MAX_JOBS='1',CUDA_VISIBLE_DEVICES='',TORCH_EXTENSIONS_DIR=os.path.join(W,'ext'),PYTHONPATH=':'.join([C,C+'/rsl_rl_local',IG]))
    lib=[q for q in glob.glob('/usr/local/cuda*/compat') if os.path.isdir(q)]; e['LD_LIBRARY_PATH']=':'.join(lib[:1]+[e.get('LD_LIBRARY_PATH','')])
    subprocess.run([sys.executable,'-c','from isaacgym import gymtorch'],env=e,cwd=C,check=True,stdout=subprocess.DEVNULL); return C,e
def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('work'); p.add_argument('ckpt',nargs='+'); p.add_argument('--delay',type=int,default=1); p.add_argument('--fric',type=float,default=0.); p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]); p.add_argument('--jobs',type=int,default=3); p.add_argument('--arm',help='arm IK for old checkpoints without stored options, e.g. vbc for WG_50000'); p.add_argument('--no-native',action='store_true'); p.add_argument('--score-only',action='store_true'); a=p.parse_args()
    os.umask(2); W=os.path.realpath(a.work); assert not W.startswith((os.path.realpath(REPO)+'/',os.path.realpath(REPO+'/../vbc-legacy'))),'WORK must be outside the repository and vbc-legacy'
    name=lambda c,m,s:os.path.join(W,'out','%s_%s_d%d_f%g_s%d.npz'%(os.path.basename(c)[:-3],m,a.delay,a.fric,s)); modes=['fixed']+([] if a.no_native else ['native'])
    if not a.score_only:
        C,e=prepare(W)
        def job(j):
            c,m,s=j; out=name(c,m,s); log=os.path.join(W,'log',os.path.basename(out)[:-4]+'.txt')
            if os.path.exists(out): os.remove(out)      # never score a file left by an earlier run
            cmd=[sys.executable,os.path.join(W,'bin/vt2_both.py'),'--out',os.path.join(W,'out'),'--ckpt',os.path.abspath(c),'--seeds',str(s),'--delay',str(a.delay),'--fric',str(a.fric)]+(['--arm',a.arm] if a.arm else [])+(['--mode','native','--orn','0.08','--ep','10','--seconds','20'] if m=='native' else [])
            r=subprocess.run(cmd,env=e,cwd=C,stdout=open(log,'w'),stderr=subprocess.STDOUT).returncode; print(('done ' if r==0 else 'FAILED, see ')+log,flush=True); return r
        with cf.ThreadPoolExecutor(a.jobs) as ex: bad=sum(map(bool,ex.map(job,[(c,m,s) for c in a.ckpt for m in modes for s in a.seeds])))
        if bad: sys.exit('%d run(s) failed'%bad)
    for c in a.ckpt: report('%s, delay %d, friction %g'%(os.path.basename(c)[:-3],a.delay,a.fric),[name(c,'fixed',s) for s in a.seeds],[name(c,'native',s) for s in a.seeds] if not a.no_native else [])
if __name__=='__main__': main()
