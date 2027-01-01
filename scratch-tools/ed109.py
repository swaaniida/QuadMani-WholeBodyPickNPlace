f='/data/team/users/suhwan/vbc-as2piper/github-export-tools/backup-as2rebot/README_KO.md'
L=open(f).read().split('\n'); i=[k for k,l in enumerate(L) if 'diag_HW2c_yawW2' in l]; assert len(i)==1
i=i[0]; assert '1/1 19:55 시작, 104, 107절' in L[i]; L[i]=L[i].replace('1/1 19:55 시작, 104, 107절','13,200회에 종료, **채택**: 104, 109절')
L.insert(i+1,'| `final2_seed1` (본학습 2: 본학습과 같고 `--yaw-weight 2`만 다름. 0회부터. 1/1 밤에 지시, 109절) | 시작 확인 전 | `c2fe167e` |'); open(f,'w').write('\n'.join(L))
