import re
src=open('goals.py').read().split("n=int(sys.argv[1])")[0]; exec(src)
n=300; I=(.38,.5,.6,.7,.8,.885); G=[]
for i in I:
    rng=np.random.default_rng(5); G+=sp(n,.4494,(.35,.70),(-72,60),1.2,i,np.full(3,.08),i)
with Pool(14) as P: o=P.map(val.goal,G,chunksize=4)
for i in I:
    s=[(g,r) for g,r in zip(G,o) if g[-1]==i]; ok=[(g,r) for g,r in s if r[1]>=0]; m=np.array([r[2] for g,r in ok]); fl=[(g,r) for g,r in ok if g[2]<.15]; dn=np.degrees([g[3] for g,r in fl])
    print('ind %.3f reach %.1f%% margin>0.1rad %.1f%% margin>0.2 %.1f%% | floor: reach %d/%d tool-down %.0f-%.0f deg, share within 60-100deg %.0f%%'%(i,100*len(ok)/n,100*(m>.1).mean(),100*(m>.2).mean(),len(fl),sum(g[2]<.15 for g,r in s),*np.percentile(dn,[5,95]),100*((dn>60)&(dn<100)).mean()))
