import json,numpy as np,glob
C='/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/59bf08d0-ba66-457e-baae-b2724ee8d137/scratchpad/curve/'
K=['Posture/pitch_floor_deg','Posture/height_floor_m','Arm/J2_limit_share_floor','RewardWeighted/leg/arm_limit','RewardWeighted/leg/base_height','RewardWeighted/leg/pitch_excess','Posture/height_air_m']
F={n:C+f for n,f in (('HW2c','h_cmp_HW2c_seed1_rlmgh3ze.json'),('V4','h_cmp_V4_seed1_ay154yz9.json'),('V4s2','h_cmp_V4_seed2_6nu87jl8.json'),('V4_delay6k','h_diag_V4_delay6k_4bl57f6z.json'),('V4d6k','h_cmp_V4d6k_seed1_4lkl4isv.json'),('W/WG','/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/w_hist.json'))}
for n,f in F.items():
    f=f.replace(C,'',1) if f.startswith(C+'/tmp') else f
    if n!='W/WG': continue
    d=[r for r in json.load(open(f)) if isinstance(r.get(K[0]),(int,float))]; 
    if not d: print(n,'none'); continue
    t=np.array([r['_step'] for r in d]); X=np.array([[r.get(k) if r.get(k) is not None else np.nan for k in K] for r in d],float); print(n,len(d),t.min(),t.max()); a=t.min()
    w=400 if t.max()-t.min()>1500 else 200
    for lo in range(int(t.min()//w*w),int(t.max())+1,w):
        s=(t>=lo)&(t<lo+w)
        if s.sum()>5: print('  %6d'%lo,*np.round(np.nanmean(X[s],0),3))
