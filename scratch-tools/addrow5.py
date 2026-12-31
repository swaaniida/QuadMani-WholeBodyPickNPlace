import sys
p=sys.argv[1]; L=open(p,encoding='utf-8').read().split('\n'); i=[k for k,l in enumerate(L) if l.startswith('| `diag_HW2k_delay`')]; assert len(i)==1 and not any('diag_HW2c_delay' in l for l in L)
L.insert(i[0]+1,'| `diag_HW2c_delay` (HW2c의 3,600회에서 갈라 `--delay-from 3600`만 바꾼 시험, 4,630회까지. 62절) | `pisf8w9t` | `e3f47021` |')
j=[k for k,l in enumerate(L) if l.startswith('| `cmp_HW2c_seed1`')][0]; L[j]=L[j].replace('`cmp_HW2c_seed1` (','`cmp_HW2c_seed1` (**본학습 후보, 62절.** '); open(p,'w',encoding='utf-8').write('\n'.join(L))
