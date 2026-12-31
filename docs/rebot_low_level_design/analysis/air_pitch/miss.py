import sys,math,numpy as np,torch
sys.path.insert(0,sys.argv[1]); import grid as G
g=torch.load; a=G.goals(1500,False); z=G.CZ+a[:,0]*a[:,1].sin(); x=a[:,0]*a[:,1].cos(); n=len(a); print('training goals above .30 m:',n)
E={}
for p in (-10,-5,0,5):
    ew,sh,q=G.settle(a,torch.full((n,),.324),torch.full((n,),math.radians(p)),40,90); E[p]=(ew.norm(dim=1)<.01).numpy()
    for lo,hi in ((.3,.5),(.5,.7),(.7,.9),(.9,1.1)):
        m=((z>=lo)&(z<hi)).numpy(); print('pitch %4d z %.1f-%.1f reached %5.1f%% n %d'%(p,lo,hi,100*E[p][m].mean(),m.sum()))
m=~E[0]; print('missed at 0:',m.sum(),'x mean %.2f z mean %.2f radius mean %.2f, |yaw| mean %.0f deg'%(x[m].mean(),z[m].mean(),a[m,0].mean(),a[m,2].abs().mean()*57.3)); 
for r0,r1 in ((.35,.45),(.45,.55),(.55,.65),(.65,.7)):
    for e0,e1 in ((-20,20),(20,40),(40,60)):
        s=((a[:,0]>=r0)&(a[:,0]<r1)&(a[:,1]*57.3>=e0)&(a[:,1]*57.3<e1)).numpy(); print('radius %.2f-%.2f elev %d-%d n %3d reached at 0: %3.0f%% at -10: %3.0f%%'%(r0,r1,e0,e1,s.sum(),100*E[0][s].mean(),100*E[-10][s].mean()))
