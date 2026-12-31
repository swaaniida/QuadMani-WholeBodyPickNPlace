import numpy as np,glob
r=lambda z:float(np.sqrt((z**2).mean()))
def ma(v,k=25): c=np.cumsum(np.concatenate([np.zeros((1,)+v.shape[1:]),v]),0); return (c[k:]-c[:-k])/k
O='hw2/out/'
for n in ('HW2c_3600_fixed_d1_f0','HW2kd_3600_fixed_d1_f0','HW2c_3600_fixed_d0_f0','V4d6k_8000_fixed_d1_f0','V4d6k_6800_fixed_d1_f0','HW2kd_3200_fixed_d1_f0'):
    o=[]
    for f in sorted(glob.glob(O+n+'_s?.npz')):
        d=np.load(f); x=d['x']; w=(d['case']!='stand')&(d['case']!='backward_0.4')&~d['fell']; fl=d['goal']>=4; dv=x[...,0]-x[...,2]; dw=x[...,1]-x[...,3]
        o.append([r(dv[:,w]),r(ma(dv[:,w])),r(dw[:,w&~fl]),r(dw[:,w&fl]),r(ma(dw)[:,w&~fl]),r(ma(dw)[:,w&fl]),(np.minimum(x[...,18:24]-d['lo'],d['hi']-x[...,18:24])<.02).mean(0)[fl&~d['fell']].mean(0)*100])
    print(n,'NO BACKWARD vx rmse %.3f ma %.3f | yaw air/floor %.3f/%.3f ma %.3f/%.3f'%tuple(np.mean([q[j] for q in o]) for j in range(6)),'joint-limit time floor J1..6',np.mean([q[6] for q in o],0).round(1))
print('native falls: seed,robot,walk,cmd at fall not logged; index overlap')
for n in ('HW2c_3600','HW2kd_3600'):
    for t in ('d1_f0','d1_f0.5','d0_f0'):
        L=[]
        for s in (1,2,3):
            for f in glob.glob(O+'%s_native_%s_s%d.npz'%(n,t,s)):
                d=np.load(f); x=d['x']
                for i in np.where(d['fell'])[0]:
                    k=np.where(x[:,i,30]>0)[0]; k=[j for j in k if x[max(0,j-1),i,8]<9 ]; j=k[0] if len(k) else -1; a=x[max(0,j-12),i]; L.append((s,int(i),str(d['case'][i]),'t%.1f'%(5+j*.02),'cmd vx %.2f yaw %.2f'%(a[2],a[3]),'goal z %.2f r %.2f'%(a[16],a[17]),'roll %.0f pitch %.0f h %.2f'%(57.3*a[9],57.3*a[10],a[8])))
        print(n,t,len(L)); [print('   ',l) for l in L]
