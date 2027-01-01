f='/data/team/users/suhwan/vbc-as2piper/github-export-tools/backup-as2rebot/README_KO.md'
t=open(f).read(); a='6,800회 판정 통과, VBC 항목 15/16: 101절) | `xsfwg18q` | `e3f47021` |'; assert t.count(a)==1
t=t.replace(a,'6,800회와 8,000회 판정 통과, VBC 항목 15/16: 101, 108절) | `xsfwg18q` | `e3f47021` |\n| `diag_HW2c_yawW2` (원인 시험: HW2c의 12,600회에서 갈라 `--yaw-weight 2`만 바꿈, 600회. 1/1 저녁에 지시, 104, 107절) | 시작 확인 전 | `c2fe167e` |'); open(f,'w').write(t)
