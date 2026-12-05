# Grasp Pose 시각화 서버 보존·실행

저장소에는 Viser 기반 시각화 서버와 재생 코드, 실제 PiPER/UMI/카메라 rig 자산이 포함돼 있다. 모델 추론 서버와 구분해서 실행한다. 자세·좌표계·선택 알고리즘은 CURRENT_STATE.md를 따른다.

## 환경

Python 3.10 또는 3.11을 사용한다. 기존 환경을 덮어쓰지 않고 새 viewer 환경을 만들 수 있다. 저장소 루트 기준:

```bash
cd low-level/grasp-pose/graspgenx-realsense
python3.10 -m venv .venv-viewer
.venv-viewer/bin/python -m pip install -r local_client/requirements-temporal.txt
```

Windows에서는 기존 REPRODUCE.md의 Python 3.11 환경을 사용한다. CPU 재생·rig 표시에는 GPU 모델 서버나 카메라가 필요하지 않다.

## 녹화 없이 실제 rig 표시

```bash
.venv-viewer/bin/python local_client/view_wrist_rig.py --rig-only --no-browser --port 8084
```

같은 컴퓨터의 브라우저에서 http://127.0.0.1:8084 로 접속한다. 원격 서버에서 실행했다면 VS Code Ports에서 8084를 전달한 후 로컬 주소로 접속한다. rig는 CAD nominal이며 실측 hand-eye 보정값은 아니다.

## 실제 녹화 재생

```bash
.venv-viewer/bin/python local_client/view_temporal.py /PATH/TO/SESSION --no-browser --port 8080
.venv-viewer/bin/python local_client/view_temporal_dual.py /PATH/TO/SESSION
.venv-viewer/bin/python local_client/view_wrist_rig.py /PATH/TO/SESSION --no-browser --port 8084
```

위 명령은 각각 독립적인 실행 예시다. 단일 temporal 재생은 8080을 사용한다. 분할 재생은 기본적으로 3개 가용 포트를 골라 한 브라우저 창에 연결하며 실행 로그에 주소를 출력한다. 기본 분할 UI의 iframe은 127.0.0.1을 참조하므로 원격 사용 시 출력된 세 포트를 모두 전달해야 한다. 기존 프로세스를 덮어쓰지 않는다.

SESSION은 `comparison.csv`, 해당 프레임의 RGB-D/mask, 후보 배열 등 실제 기록 파일이 있는 디렉터리다. session을 생략하는 기존 모드도 있으나 새 clone에는 사용자 녹화가 없으므로 명시적으로 지정하는 편이 확실하다. 이번 게시에는 원본 녹화·device calibration·학습 환경을 포함하지 않는다. 재생 기록을 새 모델 추론으로 해석하지 않는다.

## 보존한 코드

| 파일 | 역할 |
|---|---|
| `local_client/visualization.py` | Viser HTTP/WebSocket 서버·grasp/cloud/CAD 표시 |
| `local_client/view_temporal.py` | ICP 기준 temporal/ground 선택 결과 재생 |
| `local_client/view_temporal_dual.py` | 동일 시점의 위/아래 분할 3D 뷰 |
| `local_client/view_wrist_rig.py` | 실제 PiPER/UMI/D435i rig 또는 rig+녹화 표시 |
| `local_client/view_saved.py`, `view_session.py`, `view_obb_replay.py` | 저장 결과·세션·OBB 비교 재생 |
| `local_client/assets/wrist_camera_rig/` | rig URDF·설정·필수 메시·기존 출처 안내 |
| `local_client/requirements*.txt` | CPU 시각화 의존성 |
| `server/serve.py`, `tracking_service/serve.py` | GraspGenX / Tracking 추론 서버; 모델 환경·공식 가중치는 별도 준비 |

이번 보존 작업의 실제 검사 결과는 `../../_workspace-publication/visualization-preservation.json`을 참조한다. 설치·모델 추론·Windows 카메라 테스트 여부는 그 기록과 구분한다.
