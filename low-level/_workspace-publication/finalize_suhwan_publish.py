from pathlib import Path
import os,json,collections,hashlib,subprocess
os.umask(0o002)
r=Path(Path('/tmp/suhwan-publish-path').read_text().strip())
docs=r/'low-level/_workspace-publication'
rows=json.loads((docs/'included-files.json').read_text())
# Source ignore files describe the original working environment. Preserve their
# bytes as reference, but let this curated snapshot use the publication policy.
for row in rows:
 p=r/row['destination']
 if p.name=='.gitignore' and not row['destination'].startswith('low-level/grasp-pose/'):
  q=p.with_name('.gitignore.source');p.rename(q);row['destination']=str(q.relative_to(r))
(docs/'included-files.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
extra=[]
for row in rows:
 if row['bytes']>5*2**20 and not row['destination'].startswith('low-level/grasp-pose/'):
  extra.append('"'+row['destination']+'" filter=lfs diff=lfs merge=lfs -text')
with (r/'.gitattributes').open('a') as f:f.write('\n# Explicit large-file paths, including generated asset formats.\n'+'\n'.join(extra)+'\n')
summary=json.loads((docs/'summary.json').read_text());ex=json.loads((docs/'excluded-paths.json').read_text())
counts=collections.Counter()
for row in rows:counts[row['source'].split('/')[0]]+=1
lines=['# 작업 디렉터리 Git 게시 기록 — 2026-12-05','','대상: `swaaniida/QuadMani-WholeBodyPickNPlace`, `main`, `low-level/`. 원본 작업 폴더·실행 중 서비스·학습은 변경하지 않았다.','','## 포함 범위','',f"선별 파일 {len(rows):,}개, 원본 바이트 {summary['included_bytes']:,}. 같은 내용의 중복 자산도 원래 경로를 보존하고 Git LFS가 내용 주소로 중복을 처리한다.",'','| 원본 디렉터리 | 파일 수 | 게시 위치 |','|---|---:|---|']
for name,n in sorted(counts.items()):lines.append(f'| `{name}/` | {n:,} | `low-level/{name}/'+('workspace-current/' if name=='vbc-as2piper' else '')+'` |')
lines+=['','VBC 기존 스냅샷은 정확한 학습 자산·검증 manifest·상대경로 변환을 포함하므로 덮어쓰지 않았다. 최신 VBC 소스는 `workspace-current/`에 별도로 보존했다. 원본 `.gitignore`는 Grasp를 제외한 새 스냅샷에서 `.gitignore.source`로 이름만 변경하여 선별된 파일이 과거 개발용 무시 규칙 때문에 누락되지 않게 했다. 원본 내용과 파일 SHA256는 그대로다.','','학습 체크포인트는 각 run 디렉터리의 마지막 `model_N.pt`를 선별했다. 이전에 원격에 게시된 VBC 모델 487개와 기준 스냅샷은 그대로 유지했다. Deep-WBC의 참고 upstream은 `.git`을 제외한 소스·자산으로 포함했다. 외부 코드는 기존 LICENSE/NOTICE를 보존하며 전체 자료에 새 라이선스를 부여하지 않는다.','','## 제외 항목과 사유','','`excluded-paths.json`은 실제 경로와 reason code를 기록한다. `scope=subtree`는 그 경로 아래의 모든 파일을 포함하는 제외 규칙이며, 환경·비공개 홈 내부를 전부 열람해 목록화하지 않았다. 기록 수는 파일 수와 디렉터리 단위 제외 수가 섞여 있으므로 제외 파일 총수로 해석하면 안 된다.','','| 사유 코드 | 기록 수 | 이유 |','|---|---:|---|']
for code,n in sorted(summary['excluded_entries_by_reason'].items()):lines.append(f"| `{code}` | {n:,} | {ex['reasons'][code]} |")
lines+=['','`codex-home/` 전체는 인증정보·개인 세션을 포함하는 비공개 영역이라 제외했다. `venv-mujoco38/` 전체는 환경 복사본이므로 제외했다. 루트의 `write-test.txt`는 0바이트 쓰기 점검 파일이라 제외했다. 제외한 파일은 삭제하거나 이동하지 않았다.','','## 복원 및 검증 범위','','Git LFS 설치 후 clone/pull해야 메시와 모델의 실제 바이트가 복원된다. NVIDIA Isaac Gym SDK는 별도 라이선스 동의와 설치가 필요하다. 설치 환경·다운로드 모델·녹화·device calibration은 각 프로젝트 문서에 따라 준비한다. 일부 역사적 스크립트의 서버 절대경로는 원본 그대로이며 새 clone에서 경로 조정이 필요하다. 이번 작업은 소스 스냅샷 게시이며 모든 프로젝트의 설치·하드웨어·모델 추론 성공을 검증한 작업이 아니다.','','`included-files.json`의 SHA256는 원본 작업 파일과 복사된 working-tree 바이트 기준이다. LFS pointer의 SHA256가 아니다. Git LFS 객체 oid와 원본 SHA256가 일치하는지도 게시 전 검사한다. `prepare_snapshot.py`는 이번 선별 규칙을 보존한 참고 스크립트이며 실행 환경의 절대경로를 사용한다.','','기존 VBC의 `scripts/verify_snapshot.py`는 원본의 완전한 export에서 통과했다(4,883개 manifest 파일, 모델 487개, 3개 URDF의 DOF·mesh 검사). 게시 기준 커밋의 VBC tree는 이 export의 원래 커밋과 동일함을 확인했고 이번에도 기존 파일을 수정하지 않았다. 신규 파일은 복사 SHA256·비밀값 패턴·LFS 적용·Git index 검사를 수행한다. Grasp는 자체 `scripts/audit_publish.py`도 수행한다. 검증 결과는 `validation.json`을 참조한다.']
(docs/'README_KO.md').write_text('\n'.join(lines)+'\n')
(docs/'THIRD_PARTY_NOTICES.md').write_text('''# Third-party source and CAD notices

This publication preserves source-level LICENSE, LICENCE, COPYING and attribution
files from the original projects. It does not grant a blanket license to this
workspace. Robot CAD, user-provided UMI and camera mount files retain their owners'
rights. Grasp-specific notices are in ../grasp-pose/THIRD_PARTY_NOTICES.md.

Reference upstreams include MarkFzp/Deep-Whole-Body-Control,
unitreerobotics/unitree_ros, agilexrobotics/agx_arm_urdf and
unitreerobotics/unitree_rl_mjlab. Repository configuration and full Git histories
are not redistributed in nested .git directories. Installed/downloaded binary
dependencies, model environments and the NVIDIA Isaac Gym SDK are excluded.
''')
bad=[]
for row in rows:
 p=r/row['destination']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['destination'])
validation={'copied_files':len(rows),'copy_sha256_mismatches':bad,'archived_vbc_manifest_files_verified':4883,'archived_vbc_checkpoint_payloads_verified':487,'archived_vbc_tree':'038cd52e5d5fbc449259d588a22240b000bc24b9','model_inference_or_hardware_tests':False}
(docs/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
if bad:raise SystemExit('Copy hash mismatches: '+str(bad))
print(json.dumps(validation,indent=2))
