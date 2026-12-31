import sys
p=sys.argv[1]; L=open(p,encoding='utf-8').read().split('\n')
i=[k for k,l in enumerate(L) if l.startswith('| `cmp_HW2_seed1`')]; assert len(i)==1 and not any('diag_HW2k' in l for l in L)
L[i[0]+1:i[0]+1]=['| `diag_HW2k_critic` (HW2의 1,600회에서 갈라 `--critic-state 1`만 바꾼 시험, 2,430회까지. 45~46절) | `3k7r2m78` | `e3f47021` |',
 '| `diag_HW2k_nofric` (HW2의 1,600회에서 갈라 `--leg-friction 0`만 바꾼 시험. GPU 자리 때문에 약 1,650회에서 멈춤, 판정 없음) | `raif97rf` | `e3f47021` |']
open(p,'w',encoding='utf-8').write('\n'.join(L))
