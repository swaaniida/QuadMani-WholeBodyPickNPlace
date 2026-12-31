import json,sys,numpy as np
R=json.load(open(sys.argv[1])); C=[]
for r in R:
    if r['control'] not in C: C.append(r['control'])
C=[c for c in ('P','G','I','GI','GIc','GIch','GIh') if c in C]
for dr in [d for d in ('train','real','mid','high') if any(r['drive']==d for r in R)]:
    print('==',dr,'| mean EE mm (worst goal), last second'); K=[k for k in ('nominal','camera','load05','load1','weak','strong','friction','imu') ]
    print('%-6s'%'',*['%-12s'%k for k in K],'shake deg')
    for c in C:
        g=lambda k,f:[r[f] for r in R if r['drive']==dr and r['control']==c and r['case']==k]
        print('%-6s'%c,*['%-12s'%('%.1f (%.0f)'%(np.mean(g(k,'err')),max(g(k,'err')))) for k in K],'%.1f'%max(np.mean(g(k,'shake')) for k in K),'%.1f'%np.mean(g('nominal','deg')))
    for c in C:
        g=lambda k,f:np.array([r[f] for r in R if r['drive']==dr and r['control']==c and r['case']==k])
        print('%-6s'%c,'contact n%d force 1s %.0f 4s %.0f (max %.0f) over %.0f (%.0f) shake %.1f | release over %.0f (%.0f) end %.1f'%(len(g('contact','f1')),g('contact','f1').mean(),g('contact','f4').mean(),g('contact','f4').max(),g('contact','over').mean(),g('contact','over').max(),g('contact','shake').mean(),g('release','over').mean(),g('release','over').max(),g('release','end').mean()))
