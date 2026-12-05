from pathlib import Path
import json, csv, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
BASE=ROOT/'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation'
RUN=BASE/'runs/as2piper_headpiper_orin_70N_20261115T133137Z'
rows=[]; rewards=[]; summary={}
for terrain in ['flat','rough']:
    folder=BASE/f'evaluations/B70_iter45000_{terrain}_20261118'
    r=json.loads((folder/'result.json').read_text()); a=np.load(folder/'samples.npz')['physics']
    assert np.isfinite(a).all(); groups={}
    for j,(name,m) in enumerate(r['metrics'].items()):
        x=a[:,j*8:(j+1)*8]; contact=x[:,:,9:13]>2
        groups[name]={'metrics':m,'contact_norm_gt2_fraction':dict(zip(['FL','FR','RL','RR'],contact.mean((0,1)).tolist())), 'all_four_contact_fraction':float(contact.all(-1).mean()),'per_env_vx_mean_m_s':x[:,:,3].mean(0).tolist(),'per_env_ee_mean_m':x[:,:,6].mean(0).tolist(),'roll_abs_mean_deg':float(m['RewardRaw/leg/roll']*180/np.pi)}
    summary[terrain]={'groups':groups,'checkpoint_sha256':r['checkpoint_sha256'],'optimizer_steps':r['optimizer_steps'],'protocol':r['protocol'],'finite_physics':True}
    for iteration in [15000,20000,45000]:
        data=summary[terrain] if iteration==45000 else json.loads((ROOT/f'reports/deploy70_iter{iteration}_{"20261116" if iteration==15000 else "20261117"}/summary.json').read_text())[terrain]
        for name,g in data['groups'].items():
            m=g['metrics']; rows.append(dict(iteration=iteration,terrain=terrain,condition=name,vx=m['Tracking/vx_mean_m_s'],vx_rmse=m['Tracking/vx_rmse_m_s'],yaw=m['Tracking/yaw_mean_rad_s'],yaw_rmse=m['Tracking/yaw_rmse_rad_s'],ee_cm=100*m['EE/position_mean_m'],ee_p95_cm=100*m['EE/position_p95_m'],failures=m['Reset/failures'],timeouts=m['Reset/timeouts'],force_p95=m['Force/norm_p95_N'],force_p99=m['Force/norm_p99_N'],RR_contact_pct=100*g['contact_norm_gt2_fraction']['RR'],roll_abs_deg=g['roll_abs_mean_deg'],base_height_error_cm=100*m['RewardRaw/leg/base_height']))
            for k,v in m.items():
                if k.startswith('RewardWeighted/'):
                    term=k[len('RewardWeighted/'):]; rewards.append(dict(iteration=iteration,terrain=terrain,condition=name,term=term,raw=m['RewardRaw/'+term],weighted=v,absolute_share=m['RewardAbsShare/'+term]))
OUT.joinpath('summary.json').write_text(json.dumps(summary,indent=2))
for filename,table in [('comparison_15k_20k_45k.csv',rows),('reward_contributions.csv',rewards)]:
    with OUT.joinpath(filename).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
OUT.joinpath('comparison_15k_20k_45k.json').write_text(json.dumps(rows,indent=2))
logs=[]
with RUN.joinpath('ablation_metrics.jsonl').open() as f:
    for line in f:
        x=json.loads(line)
        if x['iteration']>=44500:logs.append(x)
keys=['Tracking/vx_rmse_m_s','Tracking/yaw_rmse_rad_s','EE/position_mean_m','EE/position_p95_m','Reset/failures','Force/norm_p95_N','Force/norm_p99_N']
window={'first':logs[0]['iteration'],'last':logs[-1]['iteration'],'n':len(logs),'means':{k:float(np.mean([v[k] for v in logs])) for k in keys},'failure_total':sum(v['Reset/failures'] for v in logs),'all_numeric_finite':all(np.isfinite(v) for x in logs for v in x.values() if isinstance(v,(int,float)))}
OUT.joinpath('training_window.json').write_text(json.dumps(window,indent=2))
lines=['# 70N 최종 45,000 체크포인트 검증','', '## 조건','', '- Seed 1, 지형별 32환경, 정지/전진/회전/복합 각 8환경, 40초, 초기 2초 제외.', '- 명령: 전진 0.4m/s, 회전 0.6rad/s, vy=0. DR/외란 OFF, 기존 10초 timeout 유지.', '- 배포용 history actor 사용. 기존 평가와 같은 중앙 EE 궤적. 전체 workspace·바닥 도달·실물 배포 검증은 아님.', '- 학습 코드·reward·PPO·checkpoint 변경 없음. optimizer 업데이트 0. 평가 시 훈련 manifest 소스 hash 일치 및 strict checkpoint load 확인.', '', '## 15k → 20k → 45k 비교','', '|지형|조건|vx 평균(m/s)|vx RMSE|yaw 평균(rad/s)|yaw RMSE|EE 평균(cm)|실패 reset|','|---|---|---:|---:|---:|---:|---:|---:|']
for terrain in ['flat','rough']:
    for name in ['stand','forward','turn','forward_turn']:
        g=[v for v in rows if v['terrain']==terrain and v['condition']==name]
        cells=[' → '.join(f'{v[k]:.3f}' for v in g) for k in ['vx','vx_rmse','yaw','yaw_rmse','ee_cm','failures']]
        lines.append('|'+terrain+'|'+name+'|'+'|'.join(cells)+'|')
lines+=['','## 접촉·자세','', '|지형|조건|접촉력 P95(N)|P99(N)|RR 접촉(%)|절대 roll(°)|높이 오차(cm)|', '|---|---|---:|---:|---:|---:|---:|']
for terrain in ['flat','rough']:
    for name in ['stand','forward','turn','forward_turn']:
        g=[v for v in rows if v['terrain']==terrain and v['condition']==name]
        cells=[' → '.join(f'{v[k]:.3f}' for v in g) for k in ['force_p95','force_p99','RR_contact_pct','roll_abs_deg','base_height_error_cm']]
        lines.append('|'+terrain+'|'+name+'|'+'|'.join(cells)+'|')
lines+=['','## 解釈上の制限'.replace('解釈上の制限','해석 범위'),'', '- RR 접촉은 net contact force norm >2N 비율. 양의 수직 지지력·발높이·실제 체공률과 동일하지 않음. Rough PhysX 접촉 집계 오차를 포함.', '- 높이 오차 및 roll은 절댓값 평균. 좌우 기울기 방향을 의미하지 않음.', '- Timeout은 실패 reset과 구분. 단일 seed 평가이므로 미세 차이의 유의성은 확정하지 않음.', '- Reward contribution CSV는 /100 전 weighted 값과 절대 기여도. 학습 로그는 DR·넓은 EE·외란을 포함하므로 명목 평가와 직접 혼합하지 않음.', '', '## 마지막 500 iteration 학습 로그','', '```json', json.dumps(window,indent=2), '```']

opt=json.loads(OUT.joinpath('optimizer_summary.json').read_text())
lines+=['','## 학습 Loss·성능 로그','']
for k in ['Loss/value_function','Loss/surrogate','Loss/hist_latent_loss','Loss/priv_reg_loss','Train/mean_episode_length','Train/dones','Perf/total_fps']:
    if k in opt:lines.append(f'- {k}: {opt[k]}')
OUT.joinpath('REPORT_KO.md').write_text('\n'.join(lines)+'\n')
print(json.dumps([r for r in rows if r['iteration']==45000],indent=2))
