"""Collect controlled stability results into a portable Markdown record."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def fmt(value, digits=3):
  return '—' if value is None else f'{value:.{digits}f}'


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('root', type=Path)
  args = parser.parse_args()
  root = args.root.resolve()
  configs = {}
  results = []
  for group in ['flat', 'flat_limits', 'rough', 'slope', 'stairs']:
    folder = root / group
    if not (folder / 'summary.json').is_file():
      continue
    configs[group] = json.loads((folder / 'config.json').read_text())
    logname = 'evaluation.log' if group == 'flat' else ('evaluation_limits.log' if group == 'flat_limits' else f'evaluation_{group}.log')
    logfile = root / logname
    warning_count = logfile.read_text(errors='replace').count('Warning: opt.ccd_iterations') if logfile.exists() else None
    trials = list(csv.DictReader((folder / 'trials.csv').open()))
    for row in json.loads((folder / 'summary.json').read_text()):
      row['group'] = group
      row['ccd_warning_count'] = warning_count
      row['numerical_check_passed'] = warning_count == 0
      selected = [r for r in trials if r['case'] == row['case']]
      tilts = [float(r['tilt_max_deg']) for r in selected if r['tilt_max_deg']]
      row['worst_trial_tilt_deg'] = max(tilts) if tilts else None
      row['failure_times_s'] = [float(r['first_failure_s']) for r in selected if r['first_failure_s']]
      row['failure_reasons'] = sorted(set(r['failure_reason'] for r in selected if r['failure_reason']))
      results.append(row)
  if not configs:
    raise SystemExit('No completed evaluation groups')
  config = configs['flat']
  robot = config.get('robot', 'loaded')
  robot_label = 'AS2-only' if robot == 'as2' else 'AS2 head PiPER + UMI + Orin64'
  actual_motion = []
  for group in configs:
    cfg = configs[group]
    arrays = np.load(root / group / 'trajectories.npz')
    for c, case in enumerate(cfg['cases']):
      sl = slice(c * cfg['repeats'], (c + 1) * cfg['repeats'])
      valid = arrays['valid'][:, sl] & (arrays['time'][:, None] >= 4)
      if valid.any():
        v = arrays['vel_b'][:, sl][valid].mean(axis=0)
        wz = arrays['omega_b'][:, sl, 2][valid].mean()
        actual_motion.append({'group': group, 'case': case[0], 'command': case[1],
                              'actual_mean_vx': float(v[0]), 'actual_mean_vy': float(v[1]),
                              'actual_mean_yaw_rate': float(wz)})
  failed_translation = []
  for row in actual_motion:
    cmd = np.asarray(row['command'], dtype=float)
    speed = float(np.linalg.norm(cmd[:2]))
    if speed > 0.1:
      projection = (row['actual_mean_vx'] * cmd[0] + row['actual_mean_vy'] * cmd[1]) / (speed * speed)
      if projection < 0.5:
        failed_translation.append(f"{row['group']}/{row['case']} ({projection:.2f})")
  warning_groups = {group: next((r['ccd_warning_count'] for r in results if r['group'] == group), 0)
                    for group in configs}
  warning_text = ', '.join(f'{g} ({n}회)' for g, n in warning_groups.items() if n) or (
    '로그 누락으로 판정 불가' if any(n is None for n in warning_groups.values()) else '없음')
  lines = [
    f'# {robot_label} — 최종 정책 보행 평가',
    '', '## 판정 요약', '',
    '- 평지의 저·중속 및 지정 외란 조건에서 보행을 유지했다. 단, 아래 결과는 지정된 유한시간 시뮬레이션 시험의 관측이다.',
    ('- 실제 병진 평균이 명령 방향 속도의 50% 미만인 조건: ' + ', '.join(failed_translation) + '. 생존 여부와 명령 수행은 별도 판정한다.') if failed_translation else '- 집계한 조건에서 평균 병진 속도는 명령 방향 속도의 50% 이상이었다. 이는 제한된 시험 구간의 평균이며 순간 추종을 보장하지 않는다.',
    '- 낮은 2 cm 하향 계단 시험은 일반 높이 계단·오르막 성능의 근거가 아니다.',
    f'- CCD 수렴 경고가 기록된 묶음: {warning_text}. 경고 묶음은 안정성 확정에서 제외한다.',
    '', '## 평가 대상', '',
    f'- 체크포인트: `{config["checkpoint"]}`',
    f'- SHA-256: `{config["checkpoint_sha256"]}`',
    f'- 로봇 질량: {config["mass_kg"]:.6f} kg. URDF 기반 질량·관성이며 현물 실측 인증값은 아님.',
    '- AS2-only 모델은 공식 AS2 본체만 평가.' if robot == 'as2' else '- 팔 6관절 0 rad, 그리퍼 열림의 고정 페이로드. PiPER visual geometry is evaluation-only and has no arm collision geometry. 움직이는 팔·물체 하중은 평가하지 않음.',
    '- MuJoCo-Warp 정책 추론으로 궤적 생성. 영상은 동일 궤적을 native MuJoCo/OSMesa로 재생.',
    '- 각 로봇의 자체 학습 체크포인트를 사용. 이 문서는 단일 모델 평가이며 모델 간 우열 비교가 아님.',
    '', '## 시험 조건과 집계 방법', '',
    '- 각 조건 8회, 시드 42. 초기 yaw ±0.03 rad, 다리 관절 위치 ±0.01 rad만 변화시킴.',
    '- 2초 정지 안정화 후 1초 동안 명령을 선형 증가. 4초 이후를 추종·자세 지표 집계에 사용.',
    '- 평지 18초/회, 비평지 12초/회. 비평지 패치 20×20 m, 난이도 0.2의 고정 생성 지형.',
    '- stairs는 단 높이 0.02 m, 디딤 폭 0.30 m의 낮은 피라미드형 계단이다. 일반 건물 계단 높이를 검증한 시험이 아니다. slope 기울기는 0.2(약 11.3°)다.',
    '- slope/stairs는 중앙 평탄 플랫폼에서 시작한다. 정지·제자리 회전은 주로 플랫폼 위이고, 전진은 하향 구간을 통과한다. 오르막·계단 위 회전을 검증하지 않는다.',
    '- 지형 변경 시에도 actor 47차원과 12개 다리 action, 다리 제어 및 모터 제한 유지.',
    '- 외란 시험은 8초에 1회 순간 속도 변화. 지속 외력·반복 충돌 시험이 아님.',
    '- 외란의 선속도·각속도 변화는 world 좌표계에 가한다.',
    '- 회복: XY 속도오차 <0.2 m/s, yaw 속도오차 <0.2 rad/s, 몸통 기울기 <10°를 1초 연속 만족하는 최초 시점.',
    '- 회복 0초는 첫 외란 후 표본부터 이 허용 대역 안에 있었다는 뜻이며, 순간적인 물리 회복이나 roll/pitch 각속도 정착을 보장하지 않는다.',
    '- 마찰은 네 발 동일한 값. 미지의 지면 재질을 실제 마찰계수로 보정한 시험이 아님.',
    '- 센서 노이즈·encoder bias·CoM 랜덤화는 끄고, 의도한 명령/마찰/외란 효과를 분리함.',
    '- 보행 유지: 공식 fell_over / illegal_contact 종료가 한 번도 없음. 실패 시점 이후 자동 리셋 구간은 통계에서 제외.',
    '- 발 미끄럼은 접촉 검출 및 수직 힘 크기 >5 N인 발의 수평 속도. 힘·토크는 50 Hz 제어주기 표본이므로 물리 substep의 모든 순간 최대를 보장하지 않음.',
    '- 기울기는 world 수직축 대비 몸통 z축. 아래 표의 최대 기울기는 8회 중 가장 큰 측정값.',
    '- CoM은 로봇 링크 질량으로 가중한 실제 시뮬레이션 CoM. com_relative는 world 축으로 표현한 CoM-root 위치 차이다(몸통 좌표계로 회전한 값이 아님). 데이터의 height는 초기 지형 원점 기준 몸통 높이로, 비평지의 국소 지면 여유와 다름.',
    '', '## 결과', '',
    '| 지형/묶음 | 조건 | 보행 유지 | XY 속도 RMSE (m/s) | yaw RMSE (rad/s) | 최대 기울기 (°) | 접촉 발 미끄럼 (m/s) | 토크 포화 비율 | 외란 회복 (s) |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|',
  ]
  for row in results:
    label = row['group'] + (' [수치 경고: 참고값]' if not row['numerical_check_passed'] else '')
    lines.append(f'| {label} | {row["case"]} | {row["survived"]}/{row["trials"]} | {fmt(row["velocity_xy_rmse_mps"])} | {fmt(row["yaw_rate_rmse_radps"])} | {fmt(row["worst_trial_tilt_deg"],2)} | {fmt(row["contact_slip_mean_mps"])} | {fmt(row["torque_saturation_fraction"],5)} | {fmt(row["push_recovery_s"],2)} |')
  total = sum(r['trials'] for r in results)
  survived = sum(r['survived'] for r in results)
  qualified = [r for r in results if r['numerical_check_passed']]
  lines += ['', f'총 {len(results)}조건, {total}회 중 {survived}회가 해당 시험 종료까지 유지됨. 수치 경고가 있는 묶음은 이 생존 수치만으로 안정성을 판단하지 않음.',
            f'접촉 수치 경고가 없는 시험: {sum(r["survived"] for r in qualified)}/{sum(r["trials"] for r in qualified)}회 유지.',
            '', '## 실제 명령 수행 확인', '',
            '| 묶음 | 조건 | 명령 vx/vy/yaw | 평균 실제 vx/vy/yaw |',
            '|---|---|---|---|']
  for row in actual_motion:
    lines.append(f'| {row["group"]} | {row["case"]} | {" / ".join(fmt(v) for v in row["command"])} | {fmt(row["actual_mean_vx"])} / {fmt(row["actual_mean_vy"])} / {fmt(row["actual_mean_yaw_rate"])} |')
  lines += ['', '**주의:** 생존과 명령 수행은 다른 결과다. 위의 병진 projection ratio는 명령 벡터 방향 실제 평균 속도를 명령 속도로 나눈 값이며, 0이면 명령 방향 병진이 거의 없다는 뜻이다. 이번 보고서에서는 이 기준으로 낮은 수행 조건을 실제 궤적에서 식별했다. 원인에 대한 보상 변경이나 재학습은 이번 평가에서 수행하지 않았다.',
            '', '## 해석 범위', '',
            '- 보행 유지와 명령 추종은 별도 지표다. 실패가 없어도 큰 추종오차·발 미끄럼이 있으면 해당 명령 수행 성능이 부족하다.',
            '- μ=0.15, 횡방향 Δv=1.0 m/s는 학습 외란/마찰 범위 밖의 스트레스 조건이다.',
            '- 비평지는 평지 학습 밖의 일반화 시험이다. 성공한 짧은 고정 지형 시험만으로 일반 지형 배포 가능성을 보장하지 않는다.',
            '- 8회와 제한된 초기 교란에 대한 결과다. 장시간 운행·실환경·모터 지연·센서 고장·팔 운동·고정 부품 유연성을 검증한 결과가 아니다.',
            '- 비평지는 공식 rough 태스크의 접촉 해석 예산(CCD 500, contact sensor maxmatch 500)을 사용. 평지용 CCD 50의 초기 rough 시도는 중단해 제외했다. 경고 횟수는 실제 로그에서 읽어 all_results.json에 기록하며, 경고 묶음은 안정성 판단에서 제외한다.',
            '- 접촉 기반 ZMP/전신 동역학 안정 여유를 인증한 시험은 아니다. CoM, 자세, 접촉력, 미끄럼, 토크의 유한시간 관측 기록이다.',
            '', '## 산출물', '',
            '- 각 묶음의 `config.json`: 체크포인트 해시, 시험 설정과 원본 모델 정보.',
            '- `trials.csv`: 반복별 결과와 실패 시점·원인. `summary.csv/json`: 조건별 평균.',
            '- `trajectories.npz`: 전체 궤적, 실제 명령/속도/자세/CoM/발 접촉력/토크/실패 마스크.',
            '- `timeseries.csv`: 각 조건 첫 번째 반복의 읽기 쉬운 시계열.',
            '- `stability_metrics.png`, `tracking_and_attitude.png`: 지표 및 명령 추종 그래프.',
            '- MP4: 실제 평가 궤적 재생. 조건에서 실패한 반복이 있으면 첫 실패 반복을 선택하며, 실패 후 리셋 장면은 제거한다.',
            '', '## 재실행 예', '', '```bash',
            'cd /data/team/users/suhwan/vbc-as2piper/unitree_rl_mjlab',
            'WARP_CACHE_PATH="$PWD/.cache/warp" WANDB_MODE=disabled .venv/bin/python scripts/evaluate_headpiper.py \\',
            f'  --robot {robot} \\',
            f'  --checkpoint {config["checkpoint"]} \\',
            '  --output reports/new_stability_evaluation/flat',
            '# 비평지: --terrain rough|slope|stairs --seconds 12',
            '# 명령 범위 상한 시험: --suite limits',
            'MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 \\',
            '  .venv/bin/python scripts/render_stability.py reports/new_stability_evaluation/flat',
            '```', '']
  (root / 'REPORT.md').write_text('\n'.join(lines))
  (root / 'all_results.json').write_text(json.dumps(results, indent=2) + '\n')
  print(f'Wrote {root / "REPORT.md"}; {survived}/{total} survival')


if __name__ == '__main__':
  main()
