src=open('goals.py').read().split("n=int(sys.argv[1])")[0]; exec(src)
n=300;G=[]
for t,d,fl in(('d.08',.08,None),('d.25',.25,None),('d.50 VBC',.5,None),('d.50 +30% floor',.5,.3)):
    rng=np.random.default_rng(11); G+=sp(n,.4494,(.35,.70),(-72,60),1.2,.6,np.full(3,d),t,floor=fl)
with Pool(6) as P: o=P.map(val.goal,G,chunksize=4)
for t in dict.fromkeys(g[-1] for g in G):
    s=[(g,r) for g,r in zip(G,o) if g[-1]==t]; ok=np.array([r[1]>=0 for g,r in s]); f=np.array([g[2]<.15 for g,r in s]); print('PITCH2 %-16s reach %.1f%% floor share %.1f%% floor reach %d/%d'%(t,100*ok.mean(),100*f.mean(),ok[f].sum(),f.sum()))
