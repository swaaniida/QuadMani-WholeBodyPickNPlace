from pathlib import Path
from html.parser import HTMLParser
import os,json,hashlib,re,collections,shutil
os.umask(0o002)
src=Path('/data/team/users/suhwan');r=src/'vbc-as2piper/github-export-tools/publish-20261205';d=r/'low-level/_workspace-publication'
rows=json.loads((d/'included-files.json').read_text());existing={x['source'] for x in rows}
base=Path('vbc-as2piper/reports/ee_ground_compare_20261114/viewer')
htmls=[base/'downloads/as2piper_3d_offline.html',base/'comparison_20261118/downloads/as2piper_200N_vs_70N_3d_offline.html']
added=[]
for name in htmls:
 p=src/name;data=p.read_bytes();h=hashlib.sha256(data).hexdigest();dest=r/'low-level/vbc-as2piper/workspace-current'/name.relative_to('vbc-as2piper')
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);dest.chmod(0o664)
 row={'source':str(name),'destination':str(dest.relative_to(r)),'bytes':len(data),'sha256':h,'retention_reason':'requested_generated_offline_visualization'}
 if str(name) not in existing:rows.append(row);added.append(row)
 with (r/'.gitattributes').open('a') as f:f.write('"'+str(dest.relative_to(r))+'" filter=lfs diff=lfs merge=lfs -text\n')
# Materialize just the viewer's LFS payloads for local serving checks. This does
# not fetch old training snapshots or require any installed simulator.
viewer_rows=[x for x in rows if x['source'].startswith(str(base)+'/')]
for row in viewer_rows:
 p=r/row['destination'];h=row['sha256']
 if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
  obj=r/'.git/lfs/objects'/h[:2]/h[2:4]/h
  if obj.is_file():shutil.copyfile(obj,p)
  else:shutil.copyfile(src/row['source'],p)
 if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('Viewer asset mismatch '+str(p))
(d/'included-files.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
exc=json.loads((d/'excluded-paths.json').read_text());download_dirs={str(x.parent) for x in htmls};exc['excluded']=[x for x in exc['excluded'] if x['path'] not in download_dirs and x['path'] not in {str(p) for p in htmls}]
for folder in download_dirs:
 for p in (src/folder).iterdir():
  if p.is_file() and p.suffix=='.zip':exc['excluded'].append({'path':str(p.relative_to(src)),'scope':'file','reason':'generated_archive'})
(d/'excluded-paths.json').write_text(json.dumps(exc,ensure_ascii=False,indent=2)+'\n')
s=json.loads((d/'summary.json').read_text());s['included_files']=len(rows);s['included_bytes']=sum(x['bytes'] for x in rows);s['additional_offline_html_files']=len(added);s['excluded_entries_by_reason']=dict(collections.Counter(x['reason'] for x in exc['excluded']));(d/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
f=d/'README_KO.md';text=f.read_text();text=re.sub(r'선별 파일 [\d,]+개, 원본 바이트 [\d,]+\.',f"선별 파일 {len(rows):,}개, 원본 바이트 {s['included_bytes']:,}.",text)
counts=collections.Counter(x['source'].split('/')[0] for x in rows)
for name,count in counts.items():text=re.sub(r'\| `'+re.escape(name)+r'/` \| [\d,]+ \|',f'| `{name}/` | {count:,} |',text)
for code in ['generated_archive','generated_download']:
 if code in s['excluded_entries_by_reason']:text=re.sub(r'\| `'+code+r'` \| [\d,]+ \|',f"| `{code}` | {s['excluded_entries_by_reason'][code]:,} |",text)
 else:text=re.sub(r'\| `'+code+r'` \|[^\n]+\n','',text)
text+='''

## 시각화 보존 보완

생성된 단일 파일 오프라인 HTML 2개를 명시적으로 포함했다. `downloads/` 전체 제외는 해제하고 중복 ZIP만 개별 제외했다. 기존 HTTP 뷰어의 HTML·JS·로컬 Three.js/글꼴·manifest·바이너리 재생 데이터도 모두 보존했다. [시각화 실행 안내](VISUALIZATIONS_KO.md) 및 [파일/검증 기록](visualization-preservation.json)을 참조한다.

Grasp Pose의 Viser 서버·단일/분할 재생기·손목 rig·필수 CAD·설치 requirements는 기존 게시 파일에 포함돼 있으며, 별도 [서버 실행 안내](../grasp-pose/docs/VISUALIZATION_SERVER.md)를 추가했다. 녹화 replay에는 사용자가 보관한 실제 session이 필요하다. 영상·RGB-D 원본 녹화 전체를 이번 요청의 서버 코드와 함께 자동 게시하지는 않았다.
''';f.write_text(text)
(r/'low-level/grasp-pose/docs/VISUALIZATION_SERVER.md').write_text('''# Grasp Pose 시각화 서버 보존·실행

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
''')
(d/'VISUALIZATIONS_KO.md').write_text('''# 시각화 HTML·서버 실행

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
''')
f=r/'README.md';text=f.read_text().replace('아래 VBC 실행·성능·스냅샷 설명은 기존 2026-11-17 아카이브 기준입니다.','[시각화 HTML·재생 서버 실행](low-level/_workspace-publication/VISUALIZATIONS_KO.md) · [Grasp Pose 시각화 서버](low-level/grasp-pose/docs/VISUALIZATION_SERVER.md)\n\n아래 VBC 실행·성능·스냅샷 설명은 기존 2026-11-17 아카이브 기준입니다.');f.write_text(text)
shutil.copyfile(__file__,d/'preserve_workspace_visualizations.py')
print(json.dumps({'additional_html':len(added),'html_bytes':sum(x['bytes'] for x in added),'viewer_asset_files_preserved':len(viewer_rows),'total_source_files':len(rows)},indent=2))
