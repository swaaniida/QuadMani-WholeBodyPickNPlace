R='/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/research/'
p=R+'gpu_efficiency.md'; s=open(p).read()
a='1. 본학습은 6,144대로 혼자 돌린다. 먼저 끝나는 것이 중요하고, 확인된 조건을 유지한다.'
assert a in s
s=s.replace(a,'1. **사용자 결정 (1/1): 본학습도 실험할 것이 있을 때는 둘씩 돌린다.** 로봇은 6,144대 그대로다. 실험이 없는 동안만 혼자 돈다. 본학습은 21시간에서 최대 약 31시간이 된다.')
b='4. seed 2나 비교 학습은 본학습 뒤에 둘씩 묶어 돌린다.'; assert b in s
s=s.replace(b,'4. seed 2나 비교 학습도 본학습의 옆자리에서 돌릴 수 있다.'); s=s.replace('## 4. 제안 (아직 실행하지 않음)','## 4. 결정과 제안'); open(p,'w').write(s)
q=R+'lean_experiment_plan.md'; open(q,'a').write('''
## 70. GPU는 실험할 것이 있으면 둘씩 쓴다 (1/1 02:35, 사용자 결정)

- 본학습도 혼자 돌리지 않는다. 실험할 것이 있을 때는 옆자리에서 함께 돌린다(gpu_efficiency.md: 하나 3.8초/회, 둘 5.6초/회). 의미 없는 학습으로 자리를 채우지는 않는다.
- **일정 영향:** 계속 둘이면 HW2c 20,000회는 1/1 저녁이 아니라 1/2 02:45쯤, final_seed1은 시작부터 최대 약 31시간이다. 68절의 "약 21시간"은 혼자일 때의 값이다.
- **4,630회 뒤 빈자리에 넣을 시험:** final_design.md의 약한 근거와 62절 판정을 보고 정한다. 1순위 후보는 critic 정보를 0회부터 넣은 실물 값 설정이다(68절의 남은 위험).
''')
