import json,sys,numpy as np
for f in sys.argv[1:]:
    R=json.load(open(f)); print('##',f.split('/')[-1])
    for dr in ('train','real','mid','high'):
        for c in ('P','G','I','GI','GIc','GIcr','GIcr2'):
            g=lambda k,q:np.array([r[q] for r in R if r['drive']==dr and r['control']==c and r['case']==k])
            if not len(g('contact','f1')): continue
            print('%-6s%-4s'%(dr,c),'nominal %.1f load05 %.1f'%(g('nominal','err').mean(),g('load05','err').mean()),'| contact 1s %.0f 4s %.0f over %.0f (%.0f) | release %.0f (%.0f) | shake max %.1f'%(g('contact','f1').mean(),g('contact','f4').mean(),g('contact','over').mean(),g('contact','over').max(),g('release','over').mean(),g('release','over').max(),max(g(k,'shake').max() for k in ('nominal','load05','friction'))))
