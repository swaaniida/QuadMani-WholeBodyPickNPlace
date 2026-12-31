"""16-item scoring of any policy with the metric and pass definitions of report2.py. usage: score.py label=fixedglob[,nativeglob] ..."""
import sys,glob,json,numpy as np
spec=dict(a.split('=',1) for a in sys.argv[1:]); src=open('bin/report2.py').read()
sys.argv=['x']; exec(open('bin/an.py').read().split("runs=defaultdict")[0])
FILES={k:[sorted(glob.glob(p)) for p in (v.split(',')+[''])[:2]] for k,v in spec.items()}
COM=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']
def load(n,mode,arm): return [np.load(f) for f in FILES[n][0 if mode=='fixed' else 1]]
one_src=src[src.index('def one('):src.index('D={}')]
nat0="    ds=load(n,'native',arm); "; assert nat0 in one_src; exec(one_src.replace(nat0,"    ds=load(n,'native',arm)\n    if not ds: return o\n    "))
exec(src[src.index('mc=lambda'):src.index('fmt=lambda')])
fmt=lambda v,d,u:' / '.join((('%.'+str(d)+'f')%(z+0.)).replace('-','−') for z in v)+u
D={}
for n in spec:
    assert FILES[n][0],n
    try: D[n]=one(n,None)
    except KeyError as e: print('SKIP',n,'missing',e)
if __name__=='__main__':
    P={n:[0,0,[]] for n in D}; print('| 지표 | 목표 | '+' | '.join(D)+' |')
    for name,tg,f,ok,d,u in rows:
        c=[]
        for n in D:
            try: v=[round(float(z),d) for z in f(D[n])]
            except KeyError: c.append('-'); continue
            g=all(ok(v)); P[n][0]+=g; P[n][1]+=1; c.append(('' if g else 'X ')+fmt(v,d,u))
        print('| %s | %s | %s |'%(name,tg,' | '.join(c)))
    print({n:'%d/%d'%tuple(p[:2]) for n,p in P.items()})
    print('files',{n:[len(x) for x in FILES[n]] for n in D})
    K=['fall','ee','ee95','orn','vx','vrmse','vrmse_ma','yaw','wrmse','wrmse_ma','h','pitch','jl','sat','vy']
    for n in D:
        print('\n##',n); print('%-19s'%'case',' '.join('%8s'%k for k in K),' feet')
        for s in [c+'/'+k for c in COM for k in ('air','floor')]+['walk/air','walk/floor']:
            q=D[n][s]; print('%-19s'%s,' '.join('%8.3g'%q.get(k,np.nan) for k in K),[round(q.get('c%d'%j,np.nan)) for j in range(4)],q.get('lift',''))
        if 'native' in D[n]: print('native',D[n]['native'],{c:{k:round(v,3) for k,v in D[n]['native/'+c].items()} for c in ('stand','walk')})
        ds=load(n,'fixed',None)
        if ds[0]['x'].shape[2]>40: print('leg sat %% of time (hip thigh calf), walk floor / air: %s / %s'%tuple([round(100*float(np.mean([d['x'][:,(d['case']!='stand')&((d['goal']>=4)==k)&~d['fell']][...,32+j::3][...,:4].mean() for d in ds])),2) for j in range(3)] for k in (1,0)))
