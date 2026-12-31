W='/data/team/users/suhwan/vbc-as2piper/'
def r(p,a,b):
    s=open(p).read(); assert s.count(a)==1,(p,a,s.count(a)); open(p,'w').write(s.replace(a,b))
r(W+'docs/rebot_low_level_design/research/final_design.md','시작 조건(계획 72, 73, 75절)이 남아 있어 아직 시작하지 않는다.**','시작 조건(계획 72, 73, 75절)을 HW2c_8000이 모두 통과해 1/1 07:10에 시작을 지시했다(84절). 설계는 이것으로 확정한다.**')
r(W+'docs/rebot_low_level_design/research/final_design.md','# final_seed1 설계 초안','# final_seed1 설계')
p=W+'github-export-tools/backup-as2rebot/README_KO.md'
r(p,'최종 본학습은 final_seed1로 처음부터 최대 45,000회 돌린다(지연 6,000회부터, 72~75절, 시작 전).**','8,000회 판정 통과(84절).**')
s=open(p).read().split('\n'); i=[k for k,l in enumerate(s) if l.startswith('| `diag_HW2c_delay`')][0]
s.insert(i+1,'| `final_seed1` (**최종 본학습**, 구조 확인 학습의 설정으로 0회부터 최대 45,000회, 지연 6,000회부터. 명령은 research/final_design.md. 1/1 07:10 시작 지시, 84절) | 시작 뒤 적음 | `e3f47021` |')
open(p,'w').write('\n'.join(s))
