"""report.py CAND [CAND ...] [--write]: section 8 tables for any measured candidates. --write replaces section 8 of vbc_target.md using sec8.md."""
import sys,glob,re,json,os,numpy as np
args=sys.argv[1:]; write='--write' in args; N=[a for a in args if not a.startswith('--')]
sys.argv=['x']; exec(open('bin/an.py').read().split("runs=defaultdict")[0])
F='/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/research/vbc_target.md'
COM=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']; ARM=('vbc','full')
REF={'VBC':'b1_model_45000','START':'rebot_piper70N_45000'}   # own code, own arm control
def load(n,mode,arm):
    if n in REF: return [np.load('out/%s_%s_s%d.npz'%(REF[n],mode if mode=='fixed' else 'nativeep10o0.08',s)) for s in (1,2,3)]
    fs=['cand/pub_%s_%s_%s_s%d.npz'%(n,mode,arm,s) for s in (1,2,3)]; return [np.load(f) for f in fs]
def one(n,arm):
    o={}; ds=load(n,'fixed',arm); fl=lambda d:d['goal']>=4; sel={'walk':lambda d:d['case']!='stand','all':lambda d:d['case']!=''}
    for k,kk in enumerate(('air','floor')):
        for c in COM: sel[c+'/'+kk]=lambda d,c=c,k=k:(d['case']==c)&(fl(d)==k)
        sel['walk/'+kk]=lambda d,k=k:(d['case']!='stand')&(fl(d)==k)
    for s,fn in sel.items(): o[s]={k:float(v[0]) for k,v in agg([met(d['x'][:,fn(d)],d['fell'][fn(d)],d['lo'],d['hi']) for d in ds]).items()}
    for k,kk in enumerate(('air','floor')):   # per robot: does any foot stay up?
        P=np.concatenate([(d['x'][:,(d['case']=='stand')&(fl(d)==k)&~d['fell'],11:15]>2).mean(0) for d in ds])
        o['stand/'+kk].update(lift=int((P.min(1)<.95).sum()),robots=len(P),feet=(P<.95).sum(0).tolist())
    ds=load(n,'native',arm); o['native']={'fell':100*float(np.mean([d['fell'].mean() for d in ds])),'nfell':int(sum(d['fell'].sum() for d in ds))}
    for c in ('stand','walk'):
        R={}
        for d in ds:
            x=d['x'][:,(d['case']==c)&~d['fell']]; e=1e3*np.linalg.norm(x[...,4:7],axis=-1); h=x[...,15]>0
            con=(x[...,11:15]>2).mean(0)
            for m,v in dict(med=np.median(e[h]),over=100*(e[h]>50).mean(),mov=e[~h].mean(),orn=57.296*x[...,7][h].mean(),vrmse=np.sqrt(((x[...,0]-x[...,2])**2).mean()),wrmse=np.sqrt(((x[...,1]-x[...,3])**2).mean()),lift=100*(con.min(1)<.95).mean(),con=100*con.min(1).mean()).items(): R.setdefault(m,[]).append(v)
        o['native/'+c]={m:float(np.mean(v)) for m,v in R.items()}
    return o
D={}
arms=lambda n: ('vbc',) if n in REF else ARM
for n in N:
    for a in arms(n): D[n,a]=one(n,a)
mc=lambda o,c: min(o[c]['c%d'%j] for j in range(4)); vx=lambda o,s: (o[s+'/air']['vx']+o[s+'/floor']['vx'])/2
LE=lambda *b: (lambda v:[z<=q+1e-9 for z,q in zip(v,b)]); GE=lambda b:(lambda v:[z>=b for z in v]); VX=lambda v:[abs(v[0]-.4)<=.05+1e-9,abs(v[1]+.4)<=.05+1e-9]
p=lambda k,*cs:(lambda o:[o[c][k] for c in cs])
rows=[('넘어짐, 고정 / 무작위 목표','0%',lambda o:[o['all']['fall'],o['native']['fell']],LE(0,0),1,'%'),
('EE 위치 평균, 공중 (정지 / 보행)','≤ 27 mm',p('ee','stand/air','walk/air'),LE(27,27),1,' mm'),
('EE 위치 p95, 공중 보행','≤ 50 mm',p('ee95','walk/air'),LE(50),0,' mm'),
('EE 위치 평균, 바닥 (정지 / 보행)','≤ 20 mm',p('ee','stand/floor','walk/floor'),LE(20,20),1,' mm'),
('EE 위치 p95, 바닥 보행','≤ 40 mm',p('ee95','walk/floor'),LE(40),0,' mm'),
('EE 회전 평균, 공중 / 바닥 보행','≤ 7.5 / 4.5°',p('orn','walk/air','walk/floor'),LE(7.5,4.5),1,'°'),
('vx RMSE','≤ 0.10',p('vrmse','walk'),LE(.10),3,''),('vx RMSE, 0.5초 평균','≤ 0.08',p('vrmse_ma','walk'),LE(.08),3,''),
('평균 vx, 명령 +0.4 / −0.4','± 0.05',lambda o:[vx(o,'forward_0.4'),vx(o,'backward_0.4')],VX,2,''),
('yaw RMSE, 공중 / 바닥 보행','≤ 0.10 / 0.10',p('wrmse','walk/air','walk/floor'),LE(.10,.10),3,''),
('yaw RMSE 0.5초 평균, 공중 / 바닥 보행','≤ 0.035 / 0.04',p('wrmse_ma','walk/air','walk/floor'),LE(.035,.04),3,''),
('몸통 숙임, 공중 / 바닥 보행','≤ 5 / 15°',p('pitch','walk/air','walk/floor'),LE(5,15),1,'°'),
('정지 중 가장 적게 닿은 발, 공중 / 바닥','≥ 95%',lambda o:[mc(o,'stand/air'),mc(o,'stand/floor')],GE(95),0,'%'),
('무작위 목표, 멈춘 뒤 EE 중앙값 (정지 / 보행)','≤ 20 mm',p('med','native/stand','native/walk'),LE(20,20),1,' mm'),
('무작위 목표, 멈춘 뒤 5 cm 초과 (정지 / 보행)','≤ 4%',p('over','native/stand','native/walk'),LE(4,4),1,'%'),
('옆 방향 속도 RMS, 공중 / 바닥 보행','≤ 0.191 / 0.175',p('vy','walk/air','walk/floor'),LE(.191,.175),3,'')]
fmt=lambda v,d,u:' / '.join((('%.'+str(d)+'f')%(z+0.)).replace('-','−') for z in v)+u
cols=[(n,a) for n in N for a in arms(n)]; short=lambda n:{'VBC':'VBC 45,000','START':'출발 정책'}.get(n) or n.replace('_',' ')[:-3]+','+n[-3:]; cnt={c:0 for c in cols}; cnt15=dict(cnt); T=[]; fails={c:[] for c in cols}
for name,tg,f,ok,d,u in rows:
    cells=[]
    for c in cols:
        v=[round(float(z),d) for z in f(D[c])]; good=all(ok(v)); cnt[c]+=good; cnt15[c]+=good and name!=rows[-1][0]; cells.append(('' if good else '**미달** ')+fmt(v,d,u))
        if not good: fails[c].append(name)
    T.append('| %s | %s | %s |'%(name,tg,' | '.join(cells)))
def table(a):
    cc=[c for c in cols if c[0] in REF or c[1]==a]; k=[cols.index(c) for c in cc]
    h='| 지표 | 목표 | '+' | '.join(short(n) for n,_ in cc)+' |\n|---|--:|'+'--:|'*len(cc)+'\n'
    b='\n'.join('| '+' | '.join([r[0],r[1]]+[r[2+x] for x in k])+' |' for r in ([z.strip() for z in t.strip('|').split('|')] for t in T))
    return h+b+'\n| **통과 항목 수, 기존 15개** | | '+' | '.join('%d'%cnt15[c] for c in cc)+' |\n| **통과 항목 수, 16개** | | '+' | '.join('**%d**'%cnt[c] for c in cc)+' |'
TABLE=table('vbc')+'\n\n'+table('full')
print(TABLE); [print(c,cnt15[c],cnt[c],fails[c]) for c in cols]
print('\nstand lift: any foot <95%:'); [print(c,{k:(D[c]['stand/'+k]['lift'],D[c]['stand/'+k]['robots'],'FL FR RL RR',D[c]['stand/'+k]['feet']) for k in ('air','floor')},'native falls',D[c]['native']['nfell'],'native stand',{k:round(v,3) for k,v in D[c]['native/stand'].items()},'walk',{k:round(v,3) for k,v in D[c]['native/walk'].items()}) for c in cols]
K=['ee','ee95','orn','vx','vrmse','vrmse_ma','yaw','wrmse','wrmse_ma','h','pitch','jl','sat','tau2','vy']
for a in ARM:
    N=[n for n in N if n not in REF]
    print('\n%s: '%a+' -> '.join(N)); print('%-19s'%'case',' '.join('%-24s'%k for k in K))
    for s in [c+'/'+k for c in COM for k in ('air','floor')]+['walk/air','walk/floor']: print('%-19s'%s,' '.join('%-24s'%'>'.join('%.3g'%D[n,a][s][k] for n in N) for k in K))
json.dump({'%s %s'%c:D[c] for c in cols},open('cand/report.json','w'))
if write:
    t=open(F).read(); i=t.index('\n## 8. 후보 판정'); assert '\n## 9.' not in t; old=t[i:]
    snap=open('sec8_last.md').read(); assert old.strip()==snap.strip(),'section 8 was edited by someone else'
    new=open('sec8.md').read(); assert new.count('@@VBC@@')==new.count('@@FULL@@')==1; new='\n'+new.replace('@@VBC@@',table('vbc')).replace('@@FULL@@',table('full')).strip()+'\n'
    open(F,'w').write(t[:i].rstrip()+'\n'+new); open('sec8_last.md','w').write(new); print('WROTE',F)
