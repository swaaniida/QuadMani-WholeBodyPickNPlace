# 작업 디렉터리 Git 게시 기록 — 2026-12-05

대상: `swaaniida/QuadMani-WholeBodyPickNPlace`, `main`, `low-level/`. 원본 작업 폴더·실행 중 서비스·학습은 변경하지 않았다.

## 포함 범위

선별 파일 9,658개, 원본 바이트 6,142,493,507. 같은 내용의 중복 자산도 원래 경로를 보존하고 Git LFS가 내용 주소로 중복을 처리한다.

| 원본 디렉터리 | 파일 수 | 게시 위치 |
|---|---:|---|
| `deep-wbc-as2piper/` | 661 | `low-level/deep-wbc-as2piper/` |
| `grasp-pose/` | 165 | `low-level/grasp-pose/` |
| `piper_umi_description/` | 25 | `low-level/piper_umi_description/` |
| `robot-sources/` | 1,739 | `low-level/robot-sources/` |
| `umi_old_versions/` | 29 | `low-level/umi_old_versions/` |
| `vbc-as2piper/` | 6,127 | `low-level/vbc-as2piper/workspace-current/` |
| `vbc-legacy/` | 912 | `low-level/vbc-legacy/` |

VBC 기존 스냅샷은 정확한 학습 자산·검증 manifest·상대경로 변환을 포함하므로 덮어쓰지 않았다. 최신 VBC 소스는 `workspace-current/`에 별도로 보존했다. 원본 `.gitignore` 및 `.gitattributes`는 Grasp를 제외한 새 스냅샷에서 각각 `.gitignore.source`, `.gitattributes.source`로 이름만 변경하여 선별된 파일이 과거 개발용 무시 규칙 때문에 누락되지 않게 했다. 원본 내용과 파일 SHA256는 그대로다.

학습 체크포인트는 각 run의 마지막 `model_N.pt` 65개에 더해, 비교·평가 및 공통 초기화 참조가 확인된 80개를 추가 보존했다. 10k·20k·30k·45k 비교와 28k·40.6k·43.4k 선정 후보 등이 포함되며, 이미 포함된 마지막 모델과 중복 계산하지 않는다. 추가 모델별 경로·SHA256·참조 근거는 [checkpoint-retention.json](checkpoint-retention.json)에 기록했다. 목록/보존 hash에 등장한다는 이유만으로 비교 모델로 간주하지 않았으며, 파일명만 남은 참조는 보수적으로 보존했다. 이전에 원격에 게시된 VBC 모델 487개와 기준 스냅샷은 그대로 유지했다. Deep-WBC의 참고 upstream은 `.git`을 제외한 소스·자산으로 포함했다. 외부 코드는 기존 LICENSE/NOTICE를 보존하며 전체 자료에 새 라이선스를 부여하지 않는다.

## 제외 항목과 사유

`excluded-paths.json`은 실제 경로와 reason code를 기록한다. `scope=subtree`는 그 경로 아래의 모든 파일을 포함하는 제외 규칙이며, 환경·비공개 홈 내부를 전부 열람해 목록화하지 않았다. 기록 수는 파일 수와 디렉터리 단위 제외 수가 섞여 있으므로 제외 파일 총수로 해석하면 안 된다.

| 사유 코드 | 기록 수 | 이유 |
|---|---:|---|
| `cache` | 161 | 재생성 가능한 캐시 |
| `checkpoint` | 1,400 | 최종본·비교/평가 참조·공통 초기화로 선별되지 않은 중간 체크포인트 또는 별도 다운로드 가중치; 원본은 로컬 보존 |
| `compiled_cache` | 7 | 환경별 컴파일 캐시 |
| `compiled_output` | 14 | OS·아키텍처별 바이너리/빌드 산출물 |
| `editor_state` | 4 | 개인 편집기 상태 |
| `empty_test` | 1 | 빈 쓰기 권한 점검 파일; 프로젝트 자료 아님 |
| `environment` | 22 | 설치된 실행 환경·패키지·도구; 설치 절차로 재구성 |
| `experiment_runtime` | 573 | 실험 실행 로그·W&B 상태; 실행 중 파일과 중복 산출물 |
| `export_tooling` | 1 | 로컬 전용 export 도구·다운로드 실행파일; 새 정리 스크립트는 별도 보존 |
| `generated_archive` | 3 | 재생성 가능한 배포 압축파일 |
| `git_metadata` | 12 | 원본 저장소 내부 메타데이터; 상위 저장소에 소스 파일로 통합 |
| `grasp_ignore` | 1,479 | Grasp 프로젝트의 기존 게시 allowlist에서 제외 |
| `large_generated` | 4 | 10MiB 초과 생성 JSON/JSONL/HTML; 대규모 원시 결과 |
| `media` | 730 | 실험 영상·원시 데이터·압축 번들; 재현 가능한 소스와 요약 문서 보존 |
| `private_home` | 1 | 인증·세션·개인 설정을 포함하는 비공개 Codex 홈; 내부 파일을 읽지 않음 |
| `recursive_export` | 1 | 업로드 저장소의 재귀 복제 방지; 기존 원격 스냅샷은 보존 |
| `restricted_sdk` | 2 | NVIDIA Isaac Gym SDK; 별도 라이선스 동의 후 설치 필요 |
| `runtime` | 4 | 생성된 런타임 데이터·출력 |

`codex-home/` 전체는 인증정보·개인 세션을 포함하는 비공개 영역이라 제외했다. `venv-mujoco38/` 전체는 환경 복사본이므로 제외했다. 루트의 `write-test.txt`는 0바이트 쓰기 점검 파일이라 제외했다. 제외한 파일은 삭제하거나 이동하지 않았다.

## 복원 및 검증 범위

Git LFS 설치 후 clone/pull해야 메시와 모델의 실제 바이트가 복원된다. NVIDIA Isaac Gym SDK는 별도 라이선스 동의와 설치가 필요하다. 설치 환경·다운로드 모델·녹화·device calibration은 각 프로젝트 문서에 따라 준비한다. 일부 역사적 스크립트의 서버 절대경로는 원본 그대로이며 새 clone에서 경로 조정이 필요하다. 이번 작업은 소스 스냅샷 게시이며 모든 프로젝트의 설치·하드웨어·모델 추론 성공을 검증한 작업이 아니다.

`included-files.json`의 SHA256는 원본 작업 파일과 복사된 working-tree 바이트 기준이다. LFS pointer의 SHA256가 아니다. Git LFS 객체 oid와 원본 SHA256가 일치하는지도 게시 전 검사한다. `prepare_snapshot.py`는 이번 선별 규칙을 보존한 참고 스크립트이며 실행 환경의 절대경로를 사용한다.

기존 VBC의 `scripts/verify_snapshot.py`는 원본의 완전한 export에서 통과했다(4,883개 manifest 파일, 모델 487개, 3개 URDF의 DOF·mesh 검사). 게시 기준 커밋의 VBC tree는 이 export의 원래 커밋과 동일함을 확인했고 이번에도 기존 파일을 수정하지 않았다. 신규 파일은 복사 SHA256·비밀값 패턴·LFS 적용·Git index 검사를 수행한다. Grasp는 자체 `scripts/audit_publish.py`도 수행한다. 검증 결과는 `validation.json`을 참조한다.


## 시각화 보존 보완

생성된 단일 파일 오프라인 HTML 2개를 명시적으로 포함했다. `downloads/` 전체 제외는 해제하고 중복 ZIP만 개별 제외했다. 기존 HTTP 뷰어의 HTML·JS·로컬 Three.js/글꼴·manifest·바이너리 재생 데이터도 모두 보존했다. [시각화 실행 안내](VISUALIZATIONS_KO.md) 및 [파일/검증 기록](visualization-preservation.json)을 참조한다.

Grasp Pose의 Viser 서버·단일/분할 재생기·손목 rig·필수 CAD·설치 requirements는 기존 게시 파일에 포함돼 있으며, 별도 [서버 실행 안내](../grasp-pose/docs/VISUALIZATION_SERVER.md)를 추가했다. 녹화 replay에는 사용자가 보관한 실제 session이 필요하다. 영상·RGB-D 원본 녹화 전체를 이번 요청의 서버 코드와 함께 자동 게시하지는 않았다.
