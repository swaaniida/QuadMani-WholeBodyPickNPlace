import sys
p=sys.argv[1]; L=open(p,encoding='utf-8').read().split('\n'); i=[k for k,l in enumerate(L) if l.startswith('| `cmp_HW2c_seed1`')]; assert len(i)==1 and not any('diag_HW2k_delay' in l for l in L)
L.insert(i[0]+1,'| `diag_HW2k_delay` (HW2의 2,600회에서 갈라 `--delay-from 2600`만 바꾼 시험, 3,630회까지. 54~55절) | `v874xo18` | `e3f47021` |')
j=[k for k,l in enumerate(L) if l.startswith('| `cmp_HW2_seed1`')][0]; L[j]=L[j].replace('(**새 본학습**,','(4,000회 판정 실패로 멈추고 보존(55절).'); open(p,'w',encoding='utf-8').write('\n'.join(L))
