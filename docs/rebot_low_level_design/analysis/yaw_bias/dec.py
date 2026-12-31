import numpy as np,sys,os
D='/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/756c4d79-d405-40c5-a09b-91363684c37c/scratchpad/yb/'
MG=[0,1,3,2,4,5,7,6]; SD=[0,0,1,-1,0,0,1,-1]
def load(n,tag='a'):
    z=np.load(D+n+'.npz'); C=z['C']; X=z[tag+'X']; f=z[tag+'fell']; return C,X,f,z
def cells(C,X,f):
    e=X[:,:,0]-C[:,1]; s=e.reshape(-1,25,e.shape[1]).mean(1); r={}
    for k in range(0,len(C),4): v,y,g=C[k]; r[(round(v,1),round(y,1),int(g))]=(s[:,k:k+4],~f[k:k+4],e[:,k:k+4])
    return r
CR=[(.4,0.),(.8,0.),(-.4,0.),(0.,.6),(.4,.6)]
def crit(r,cs=CR):
    o=[]
    for G in(range(4),range(4,8)):
        q=np.concatenate([(r[(v,y,g)][0][:,r[(v,y,g)][1]]**2).ravel() for v,y in cs for g in G]); t=np.concatenate([(r[(v,y,g)][2][:,r[(v,y,g)][1]]**2).ravel() for v,y in cs for g in G]); o+=[q.mean()**.5,t.mean()**.5]
    return o
def cm(r,k): s,ok,_=r[k]; return s[:,ok].mean() if ok.any() else np.nan
def dec(r,vs,ys,G):
    """mean squares over cells v in vs, |y| in ys (both signs), goals G; returns total, undershoot, side, mirror violation, robot spread, wander"""
    T=[];U=[];Sd=[];A=[];B=[];W=[];q=lambda a,b:a*b
    for v in vs:
        for y in ys:
            for g in G:
                for sy in((1,-1) if y else (1,)):
                    k=(v,round(sy*y,1)+0.,g); s,ok,_=r[k]; T.append((s[:,ok]**2).mean()); m=s.mean(0)
                    W.append(np.mean([s[:,i].var() for i in range(4) if ok[i]])); B.append(m[ok].var(ddof=1) if ok.sum()>1 else 0)
                    h=lambda v,y,g:(np.array([r[(v,y+0.,g)][0][:,:2].mean(),r[(v,y+0.,g)][0][:,2:].mean()]))
                    Y=round(sy*y,1); a=h(v,Y,g); b=h(v,-Y,MG[g]); es=(a-b)/2; ea=(a+b)/2
                    c=h(v,-Y,g); d=h(v,Y,MG[g]); es2=(c-d)/2; u=(es-es2)/2; o=(es+es2)/2
                    A.append(ea[0]*ea[1]); U.append(u[0]*u[1]); Sd.append(o[0]*o[1])
    return [np.mean(x)*1e4 for x in(T,U,Sd,A,B,W)]
if __name__=='__main__':
    for n in sys.argv[1:]:
        if not os.path.exists(D+n+'.npz'): continue
        C,X,f,z=load(n); r=cells(C,X,f); c=crit(r); cf=crit(r,[k for k in CR if k[0]>=0]); print('\n== %s fell %d | criterion slow air %.3f floor %.3f (rmse %.3f %.3f) | without backward %.3f %.3f'%(n,f.sum(),c[0],c[2],c[1],c[3],cf[0],cf[2]))
        for nm,vs,ys in(('stand',(0.,),(0.,)),('fwd .4/.8',(.4,.8),(0.,)),('back',(-.4,),(0.,)),('turn .6/1',(0.,),(.6,1.)),('fwd+turn',(.4,),(.3,.6,1.))):
            for gn,G in(('air',range(4)),('floor',range(4,8))):
                d=dec(r,vs,ys,G); print('  %-10s %-5s slow rms %.3f | MSx1e4 total %6.1f undershoot %5.1f side %5.1f mirror-viol %5.1f robots %5.1f wander %5.1f'%(nm,gn,(d[0]/1e4)**.5,*d))
        g=lambda v,y,G:np.mean([(cm(r,(v,y,k))-cm(r,(v,-y,k)))/2/y+1 for k in G]); print('  gain air/floor: turn .6 %.2f %.2f, 1.0 %.2f %.2f | fwd .3 %.2f %.2f .6 %.2f %.2f 1.0 %.2f %.2f'%tuple(x for v,y in((0.,.6),(0.,1.),(.4,.3),(.4,.6),(.4,1.)) for x in(g(v,y,range(4)),g(v,y,range(4,8)))))
        o=lambda v,ys,k:np.mean([cm(r,(v,s*y+0.,k)) for y in ys for s in((1,-1) if y else (1,))]); 
        for nm,v,ys in(('fwd .4',.4,(0.,)),('fwd .8',.8,(0.,)),('turn',0.,(.6,1.)),('fwd+turn',.4,(.3,.6,1.))): print('  offset %-9s'%nm,'air ctr %+.3f %+.3f L %+.3f R %+.3f | floor ctr %+.3f %+.3f L %+.3f R %+.3f'%tuple(o(v,ys,k) for k in range(8)))
