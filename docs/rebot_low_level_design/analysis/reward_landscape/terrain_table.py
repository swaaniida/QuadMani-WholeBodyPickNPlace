import numpy as np,sys
B=[(-.01,.012,'0-1'),(.012,.042,'2-4'),(.042,.062,'5-6'),(.062,.082,'7-8'),(.082,.2,'9-10')]
T=['tracking_lin_vel_sym','tracking_ang_vel','stand_still','walking_dof','base_height','pitch_excess','roll','arm_limit','stand_no_contact','feet_height','tracking_contacts_shaped_force','tracking_contacts_shaped_vel','feet_air_time','feet_drag','collision','lin_vel_z','ang_vel_xy','hip_pos','dof_acc','action_rate']
for ck in sys.argv[1:]:
    X=np.load(ck+'.npz'); tile=X['tile']; kind=X['kind']; n=len(tile); ok=np.cumsum(X['reset'],0)==0; t=np.arange(ok.shape[0])*.02; ok&=((t>2)&(t<9))[:,None]
    fell=X['reset'][t<9].max(0)
    print('=====',ck)
    print('ended within 9 s, by bump height cm (stand/fwd/turn):',{b:[('%d/%d'%(fell[(tile>lo)&(tile<=hi)&(kind==k)].sum(),((tile>lo)&(tile<=hi)&(kind==k)).sum())) for k in range(3)] for lo,hi,b in B})
    for name,sel in (('stand',kind==0),('move',kind>0)):
        print('--',name); cols=[]; lab=[b for _,_,b in B]
        def row(k,f,fmt='%8.3f'): print('%-32s'%k,' '.join(fmt%f((tile>lo)&(tile<=hi)&sel) for lo,hi,_ in B))
        print('%-32s'%'bump height [cm]',' '.join('%8s'%b for b in lab)); m=lambda k:(lambda s:X[k][:,s][ok[:,s]].mean())
        row('leg reward',m('leg')); row('arm reward',m('arm'))
        for k in T:
            if k in X and abs(X[k]).max()>0: row(k,m(k))
        row('lean deg',m('pitch'),'%8.1f'); row('EE mm',lambda s:1e3*X['ee'][:,s][ok[:,s]].mean(),'%8.1f'); fl=X['goal_h']<.2
        row('EE mm floor goals',lambda s:1e3*X['ee'][:,s][ok[:,s]&fl[:,s]].mean(),'%8.1f'); row('arm short floor rad',lambda s:X['short'][:,s][ok[:,s]&fl[:,s]].mean()); row('arm short air rad',lambda s:X['short'][:,s][ok[:,s]&~fl[:,s]].mean()); row('floor goal share',lambda s:fl[:,s][ok[:,s]].mean())
        row('goal<5cm share',lambda s:(X['goal_h'][:,s][ok[:,s]]<.05).mean()); row('goal inside ground share',lambda s:(X['goal_clear'][:,s][ok[:,s]]<0).mean(),'%8.4f')
        row('height ref: mean-min ground mm',lambda s:1e3*(X['g_mean']-X['g_ref'])[:,s][ok[:,s]].mean(),'%8.1f'); row('ref ground jump mm rms/step',lambda s:1e3*np.sqrt((np.diff(X['g_ref'],axis=0)[:,s][ok[1:,s]]**2).mean()),'%8.2f'); row('mean ground jump mm rms/step',lambda s:1e3*np.sqrt((np.diff(X['g_mean'],axis=0)[:,s][ok[1:,s]]**2).mean()),'%8.2f')
        row('ref ground std in time mm',lambda s:1e3*np.mean([X['g_ref'][ok[:,i],i].std() for i in np.where(s)[0] if ok[:,i].sum()>50]),'%8.1f'); row('feet in contact',m('feet_on'),'%8.2f'); row('load N',m('load'),'%8.0f'); row('height above ref m',m('h_ref')); row('height above mean ground m',m('h_mean'))
