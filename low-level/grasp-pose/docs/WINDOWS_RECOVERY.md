# Windows 클라이언트 백업과 복원

공개 Git에는 실행 코드, 요구사항, 서버 설치 스크립트, 모델 출처와 고정 revision, 장착 형상, 선별한 검증 문서를 보관한다. 이전 Windows 배포본의 원본 RGB-D, 실험 결과와 ZIP은 [공개 Git LFS 백업](../recovery/windows-20261228/README.md)에서 복원한다. 이 문서는 복구 순서를 다루며, 실제 서버 설치와 모델 준비는 [REPRODUCE.md](REPRODUCE.md)를 따른다.

## 클라이언트 재설치

```powershell
git clone https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git
Set-Location .\QuadMani-WholeBodyPickNPlace\low-level\grasp-pose\graspgenx-realsense\local_client
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-temporal.txt
.\.venv\Scripts\python.exe -m pip check
```

백업 시 확인한 Python은 3.11.9다. 같은 Windows 환경의 패키지 버전을 재현할 때는 당시 설치된 버전은 [Windows 패키지 목록](../graspgenx-realsense/configs/client-windows-freeze.txt)을 참조한다. 새 환경에는 먼저 위의 requirements를 설치한다. `.venv`는 새 경로에서 생성한다. SSH 접속에는 서버 접근 권한과 해당 장치에서 설정한 SSH 키가 필요하다. 모델 가중치와 서비스 설치는 [DEPENDENCIES.json](DEPENDENCIES.json) 및 [REPRODUCE.md](REPRODUCE.md)를 참조한다.

## 원본 파일 복원

Windows 백업의 `windows-snapshot/`는 삭제 전 배포 폴더 구조를 보존한다. 정확히 같은 Windows 배포 상태를 재현하려면 이 디렉터리를 새 위치에 복사한 뒤 해당 `local_client`에서 가상환경을 생성한다. Git의 최신 실행 코드로 이전 결과만 다시 보려면 복제한 `local_client`에 원하는 데이터 디렉터리를 가져온다.

| 백업 경로 | 내용과 사용법 |
| --- | --- |
| `local_client/outputs/tracking_temporal/auto_sessions/<session>/` | RGB-D/마스크 `frames/`, 원본 후보 `all_candidates/`, 선택 `samples/`, ICP 및 비교 CSV/NPZ/JSON을 세션 단위로 유지한다. `view_temporal.py <session-folder>`로 재생한다. |
| `local_client/outputs/tracking/auto_sessions/<session>/` | 이전 자동 추론과 카메라 재생 기록을 `view_session.py <session-folder>`로 연다. |
| `local_client/outputs/{rgb,depth,pointcloud,grasps,benchmarks}/` | 수동 ROI와 개별 추론 결과, cloud 및 지연 측정 원본이다. `view_saved.py <grasp-npz>`로 다시 본다. |
| `local_client/obb-replay-input.zip`, `local_client/obb-branch-results.zip` | 서버 분석 입출력이다. 원본 세션을 함께 복원하면 `view_obb_replay.py <session-folder> --results <results.zip>`로 기존 결과를 본다. |
| `local_client/example_results/`, `local_client/example_auto_session/` | Windows 배포본에 들어 있던 예제와 smoke replay 입력이다. |
| `local_client/assets/`, `local_client/*-update.zip`, `MANIFEST.json` | 당시의 장착 형상, 업데이트 ZIP과 최초 배포 매니페스트다. Git의 장착 형상은 후속 clocking 변경을 포함하므로 당시 화면과 맞춰야 할 때는 함께 보존된 원본 assets를 사용한다. |

백업의 `windows-snapshot-sha256.json`에 파일별 바이트 수와 SHA-256이 있다. 파일을 옮긴 뒤 해당 목록과 비교하면 원본 누락이나 변경을 검출할 수 있다. RGB-D 분석과 재생에 필요한 상대 경로를 보존하려면 세션 폴더 전체를 복사한다. 센서 timestamp, 추론 결과와 ICP 변환은 동일 Frame ID에 연결되어 있다.

선택 점수와 그리퍼 좌표계는 [CURRENT_STATE.md](CURRENT_STATE.md)에 있다. 실험값의 해석 범위와 기존 문제 해결 기록은 [LESSONS.md](LESSONS.md)를 참조한다.
