import sys
p=sys.argv[1]; L=open(p,encoding='utf-8').read().split('\n'); i=[k for k,l in enumerate(L) if l.startswith('| `diag_HW2k_nofric`')]; assert len(i)==1 and not any('cmp_HW2c_seed1' in l for l in L)
L.insert(i[0]+1,'| `cmp_HW2c_seed1` (위 critic 시험의 2,431회에서 같은 설정으로 20,000회까지 이어 감. 53절) | `rlmgh3ze` | `e3f47021` |'); open(p,'w',encoding='utf-8').write('\n'.join(L))
