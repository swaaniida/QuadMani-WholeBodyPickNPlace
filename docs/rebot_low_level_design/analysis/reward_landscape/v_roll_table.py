import sys,numpy as np
T=['tracking_lin_vel_sym','tracking_ang_vel','walking_dof','stand_still','tracking_contacts_shaped_force','tracking_contacts_shaped_vel','feet_height','base_height','collision','work','roll','stand_no_contact','pitch_excess','arm_limit','feet_drag','hip_pos','dof_pos_limits','ang_vel_xy']
for f in sys.argv[1:]:
    z=np.load(f); X={k.replace('leg/',''):z[k] for k in z.files}; g=X['goal_h']; mv=np.abs(X['cmd'])>.01; sh=X['short']; N=g.size
    print('==',f.split('/')[-1],'steps',N,'floor<.20 %.3f <.15 %.3f <.10 %.3f | short>0 %.3f >.1 %.3f | arm_limit mean %.4f share of it from <.20: %.2f | pitch cost %.3f reset/1000 %.2f'%((g<.2).mean(),(g<.15).mean(),(g<.1).mean(),(sh>0).mean(),(sh>.1).mean(),X['arm_limit'].mean(),X['arm_limit'][g<.2].sum()/X['arm_limit'].sum(),X['pitch_excess'].mean(),1e3*X['reset'].mean()))
    for n,m in (('all',g>-9),('floor walk',(g<.2)&mv),('floor stand',(g<.2)&~mv),('mid .2-.45 walk',(g>=.2)&(g<.45)&mv),('high walk',(g>=.45)&mv),('high stand',(g>=.45)&~mv)):
        print('%-16s %.3f leg %.3f arm %.3f pitch %5.1f h %.3f ee %3.0f vx/cmd %.2f/%.2f J2 %.2f short %.3f | '%(n,m.mean(),X['leg'][m].mean(),X['arm'][m].mean(),X['pitch'][m].mean(),X['h'][m].mean(),1e3*X['ee'][m].mean(),X['vx'][m].mean(),X['cmd'][m].mean(),X['j2'][m].mean(),sh[m].mean())+' '.join('%s %+.2f'%(t[:22],X[t][m].mean()) for t in T if t in X and abs(X[t][m].mean())>.015))
    C=[k for k in X if k[:1]=='c' and k[1:3].isdigit()]
    if C:
        for n,m in (('floor walk',(g<.2)&mv),('floor stand',(g<.2)&~mv),('mid walk',(g>=.2)&(g<.45)&mv),('high walk',(g>=.45)&mv)):
            print('  contact %% %-11s'%n,' '.join('%s %.1f'%(c[4:],100*X[c][m].mean()) for c in C if X[c][m].mean()>.004), '| gripper z %.3f'%X['zmin'][m].mean())
        m=(g<.2)&mv
        for a,b in ((-90,-9),(-9,-6),(-6,-3),(-3,0),(0,4),(4,90)):
            k=m&(X['pitch']>=a)&(X['pitch']<b)
            if k.sum()>300: print('   floor walk pitch %d..%d n %d leg %.2f coll %.2f vel %.2f armlim %.2f goal_h %.3f short %.3f'%(a,b,k.sum(),X['leg'][k].mean(),X['collision'][k].mean(),X['tracking_lin_vel_sym'][k].mean(),X['arm_limit'][k].mean(),g[k].mean(),sh[k].mean()))
