import numpy as np,sys
def load(names):
    D=[np.load('out/%s.npz'%n) for n in names]; return dict(acc=np.concatenate([d['acc'] for d in D]),cnt=np.concatenate([d['cnt'] for d in D]),off=np.concatenate([d['off'] for d in D]),names=list(D[0]['names']),nr=int(D[0]['nr']),mix=float(D[0]['mix']))
if __name__=='__main__':
    d=load(sys.argv[1:]); n=d['names']; pick=['pitch','wanted','err','height','goal_z','fail','ee','j2lim','vx','cmd_vx','leg_total','arm_total','leg/pitch_excess']
    for c,l in ((3,'low walk'),(2,'low stand'),(1,'high walk')):
        print(l,pick)
        for o in np.unique(d['off']):
            k=d['off']==o; a=d['acc'][k,c].sum(0)/d['cnt'][k,c].sum(); print('%5.0f n%6d'%(o,d['cnt'][k,c].sum()),' '.join('%8.3f'%a[n.index(p)] for p in pick))
