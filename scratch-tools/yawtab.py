import json,glob,os,sys
for d in sorted(glob.glob(sys.argv[1]+'/*/')):
    f=glob.glob(d+'eval*.json'); n=os.path.basename(d[:-1])
    if not f: print(n,'no report',open(d+'log').read()[-300:]); continue
    R=json.load(open(f[0]))['results']; p=lambda k,m,q:'%.*f/%.*f'%(q,R[k+'/air'][m],q,R[k+'/floor'][m])
    print('%-18s'%n,'yaw turn',p('turn_0.6','yaw',2),'fwd-turn',p('forward_turn','yaw',2),'| vx.4',p('forward_0.4','vx',2),'.8',p('forward_0.8','vx',2),'| EE stand',p('stand','ee_mm',0),'.4',p('forward_0.4','ee_mm',0),'.8',p('forward_0.8','ee_mm',0),'| pitch stand',p('stand','pitch_deg',1),'walk',p('forward_0.4','pitch_deg',1),'| fall %.0f'%max(v['fall_pct'] for v in R.values()))
