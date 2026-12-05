# 시각화 HTML·서버 실행

저장소 루트에서 Git LFS 객체를 받은 뒤 사용한다:

```bash
git lfs pull
```

## 단일 파일 오프라인 HTML

아래 두 파일은 로봇 형상·기록·Three.js·글꼴을 내장하고 있으므로 실제 HTML 파일을 내려받아 Chrome/Edge에서 열면 된다.

- `low-level/vbc-as2piper/workspace-current/reports/ee_ground_compare_20261114/viewer/downloads/as2piper_3d_offline.html`: 10k/20k/30k/45k, vy=0 보행+EE36초 및 바닥 EE64초 재생
- `low-level/vbc-as2piper/workspace-current/reports/ee_ground_compare_20261114/viewer/comparison_20261118/downloads/as2piper_200N_vs_70N_3d_offline.html`: 이전200N과 현재70N 비교 재생

체크포인트 전환·4분할·시점·시간·속도·반복 재생 기능이 기존 생성본 그대로다. 중복 ZIP은 제외했다. Three.js 및 글꼴 라이선스는 같은 viewer의 vendor 폴더에 보존돼 있다.

## HTTP 뷰어

```bash
cd low-level/vbc-as2piper/workspace-current/reports/ee_ground_compare_20261114/viewer
PORT=8774 bash serve.sh
```

http://127.0.0.1:8774/ 와 http://127.0.0.1:8774/comparison_20261118/ 를 사용한다. 원격이면 해당 포트를 전달한다. 이미 서버가 실행 중인 경우 새 포트를 지정한다. HTML만 떼어 열기보다 이 경로의 JS, vendor, manifest, datasets와 *.bin을 함께 유지해야 한다. 이 경로의 데이터는 모두 보존했다.

`mujoco_mount_compare/interactive_head_mount/index.html` 및 `low-level/deep-wbc-as2piper/tools/interactive_head_mount/index.html`도 원래 위치에 포함돼 있다. 과거 형상·시점의 자료일 수 있으므로 보고서의 검증 시점을 확인한다.

## Grasp Pose 시각화 서버

[실행 코드·환경·포트·녹화 요구 사항](../grasp-pose/docs/VISUALIZATION_SERVER.md)을 참조한다. 녹화 없이 `view_wrist_rig.py --rig-only`로 실제 CAD rig를 표시할 수 있다. temporal/dual/OBB 재생은 본인이 보관한 실제 녹화 session을 지정한다.

이 자료는 기존 결과 재생이며 새 학습·rollout·모델 추론이 아니다. 이번 정리의 실제 검사 범위는 [검증 기록](visualization-preservation.json)에 기록한다.
