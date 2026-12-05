# QuadMani-WholeBodyPickNPlace

## 2026-12-05 작업 디렉터리 통합

현재 서버의 프로젝트 디렉터리를 `low-level/<원래 디렉터리명>/`으로 정리했습니다.

| 경로 | 내용 |
|---|---|
| [deep-wbc-as2piper](low-level/deep-wbc-as2piper/) | Deep Whole-Body Control AS2 포팅 코드·참고 upstream·모델 자산 |
| [grasp-pose](low-level/grasp-pose/) | RealSense / Tracking SAM / GraspGenX 소스·문서·CAD |
| [piper_umi_description](low-level/piper_umi_description/) | PiPER + UMI ROS 모델 패키지 |
| [robot-sources](low-level/robot-sources/) | Unitree 및 AGX 원본 URDF·메시·출처 |
| [umi_old_versions](low-level/umi_old_versions/) | 이전 UMI 모델 보존 |
| [vbc-as2piper/workspace-current](low-level/vbc-as2piper/workspace-current/) | 2026-12-05 현재 VBC 작업본의 코드·설정·자산·선별 모델 |
| [vbc-legacy](low-level/vbc-legacy/) | 읽기 전용 B1 + Z1 baseline 소스·자산·run별 마지막 모델 |

기존 `low-level/vbc-as2piper/`의 2026-11-17 검증 스냅샷과 체크포인트는 그대로 보존했습니다. 최신 작업본과 당시 학습 자산을 섞지 않도록 현재 VBC는 `workspace-current/`에 있습니다. 학습·서비스를 실행하거나 원본 파일을 변경하지 않았습니다.

[포함·제외 사유 및 재현 한계](low-level/_workspace-publication/README_KO.md) · [포함 파일 SHA256](low-level/_workspace-publication/included-files.json) · [제외 경로와 사유](low-level/_workspace-publication/excluded-paths.json)

[시각화 HTML·재생 서버 실행](low-level/_workspace-publication/VISUALIZATIONS_KO.md) · [Grasp Pose 시각화 서버](low-level/grasp-pose/docs/VISUALIZATION_SERVER.md)

아래 VBC 실행·성능·스냅샷 설명은 기존 2026-11-17 아카이브 기준입니다.


사족보행 로봇과 매니퓰레이터를 이용한 전신 Pick-and-Place 프로젝트입니다. Low-Level 이외의 구성도 함께 관리할 수 있도록 하위 디렉터리를 분리합니다.

## 구성

| 경로 | 내용 |
|---|---|
| [low-level/vbc-as2piper](low-level/vbc-as2piper/README_KO.md) | AS2 + PiPER + UMI + Orin의 VBC Low-Level 코드·모델·자산·실험 인계 |

## VBC Low-Level 시작점

- [현재 상태와 검증 결과](low-level/vbc-as2piper/docs/CURRENT_STATE_KO.md)
- [설치·학습·평가](low-level/vbc-as2piper/docs/REPRODUCTION_KO.md)
- [누적 지식·설계 변경·실패 사례](low-level/vbc-as2piper/docs/KNOWLEDGE_KO.md)
- [체크포인트 목록](low-level/vbc-as2piper/docs/checkpoint_index.json)
- [파일 검증 및 외부 의존성](low-level/vbc-as2piper/docs/EXTERNAL_DEPENDENCIES_KO.md)

## 내려받기

모델·메시·평가 데이터는 Git LFS를 사용합니다. Git LFS를 설치한 상태에서 clone한 뒤 실제 객체를 받습니다.

```bash
git clone https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git
cd QuadMani-WholeBodyPickNPlace
git lfs pull
python3 low-level/vbc-as2piper/scripts/verify_snapshot.py
```

Isaac Gym Preview4는 라이선스 동의 후 별도로 확보해야 합니다. 학습에는 문서에 명시된 Python/CUDA 환경도 필요합니다. 인증정보와 SDK 바이너리는 이 저장소의 소스 스냅샷에 포함하지 않습니다.

## 스냅샷 범위

VBC 패키지는 2026-11-17 스냅샷입니다. 현재70N 계열은31,800까지, 이전200N 계열은45,000까지의 저장 모델을 포함합니다. 70N의 성능 검증은20k까지 진행됐으며, 실기 배포 완료 모델이 아닙니다. 이후 원래 서버에서 생성되는 결과는 자동으로 추가되지 않습니다.
