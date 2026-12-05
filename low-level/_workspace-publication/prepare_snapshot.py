from pathlib import Path
import os, re, json, hashlib, shutil, subprocess, collections, stat

os.umask(0o002)
SRC=Path('/data/team/users/suhwan')
OUT=Path('/tmp/suhwan-publish-path').read_text().strip()
OUT=Path(OUT)
ENV=os.environ.copy()
ENV['PATH']=str(SRC/'vbc-as2piper/github-export-tools/bin')+':'+ENV['PATH']
ROOTS=['deep-wbc-as2piper','grasp-pose','piper_umi_description','robot-sources','umi_old_versions','vbc-as2piper','vbc-legacy']
DENY={'.git':'git_metadata','.cache':'cache','__pycache__':'cache','.pytest_cache':'cache','.torch_extensions':'compiled_cache','.deps':'environment','.wandb_deps':'environment','node_modules':'environment','.gui-tools':'environment','.python':'environment','.bootstrap':'environment','wandb':'experiment_runtime','launch_logs':'experiment_runtime','local_logs':'experiment_runtime','terrain_cache':'cache','recordings':'recordings','recorded_frames':'recordings','dist':'generated_archive','downloads':'generated_download','github-export':'recursive_export','github-export-tools':'export_tooling','build':'compiled_output','.idea':'editor_state','.vscode':'editor_state','.runtime':'runtime','example_results':'runtime','example_auto_session':'runtime'}
REASONS={
 'private_home':'인증·세션·개인 설정을 포함하는 비공개 Codex 홈; 내부 파일을 읽지 않음',
 'environment':'설치된 실행 환경·패키지·도구; 설치 절차로 재구성',
 'git_metadata':'원본 저장소 내부 메타데이터; 상위 저장소에 소스 파일로 통합',
 'cache':'재생성 가능한 캐시','compiled_cache':'환경별 컴파일 캐시',
 'experiment_runtime':'실험 실행 로그·W&B 상태; 실행 중 파일과 중복 산출물',
 'recordings':'녹화·원시 입력 데이터; 소스 배포에서 제외',
 'generated_archive':'재생성 가능한 배포 압축파일',
 'generated_download':'자동 생성 다운로드·오프라인 뷰어 번들',
 'recursive_export':'업로드 저장소의 재귀 복제 방지; 기존 원격 스냅샷은 보존',
 'export_tooling':'로컬 전용 export 도구·다운로드 실행파일; 새 정리 스크립트는 별도 보존',
 'compiled_output':'OS·아키텍처별 바이너리/빌드 산출물',
 'editor_state':'개인 편집기 상태','runtime':'생성된 런타임 데이터·출력',
 'credential':'인증 파일 이름/형식; 내용을 읽거나 복사하지 않음',
 'restricted_sdk':'NVIDIA Isaac Gym SDK; 별도 라이선스 동의 후 설치 필요',
 'grasp_ignore':'Grasp 프로젝트의 기존 게시 allowlist에서 제외',
 'checkpoint':'중간 학습 체크포인트; run별 마지막 model_N.pt만 선별 (기존 원격 모델은 보존)',
 'media':'실험 영상·원시 데이터·압축 번들; 재현 가능한 소스와 요약 문서 보존',
 'large_generated':'10MiB 초과 생성 JSON/JSONL/HTML; 대규모 원시 결과',
 'secret_pattern':'소스에서 비밀값 패턴 발견; 내용은 보고서에도 기록하지 않음',
 'special_file':'일반 파일이 아닌 소켓·장치·깨진 링크 등',
 'empty_test':'빈 쓰기 권한 점검 파일; 프로젝트 자료 아님'}
SECRET=re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|(?:WANDB_API_KEY|api_key|access_token)\s*[:=]\s*[\x22\x27][A-Za-z0-9_-]{30,}[\x22\x27]')
excluded=[];included=[];links=[];models={}
def exclude(p,reason,scope='file'):
 excluded.append({'path':str(p.relative_to(SRC)),'scope':scope,'reason':reason})
def dir_reason(p):
 n=p.name
 if n in DENY:return DENY[n]
 if n.startswith(('.venv','venv-')) or n=='venv':return 'environment'
 if n.startswith('outputs'):return 'runtime'
 if n in {'.ssh','.aws','.config'}:return 'credential'
 if n=='isaacgym' and p.parent.name=='third_party':return 'restricted_sdk'
 return None
def file_reason(p):
 n=p.name;ext=p.suffix.lower()
 if n in {'auth.json','credentials.json','.netrc','.git-credentials','credentials','token','tokens.json'} or n.startswith(('.env','id_rsa','id_ed25519')) or ext in {'.pem','.key','.p12','.pfx'}:return 'credential'
 if n in {'.DS_Store','Thumbs.db'}:return 'editor_state'
 if n=='.git':return 'git_metadata'
 if ext in {'.pyc','.pyo','.so','.a','.o','.dll','.dylib','.exe'} or '.so.' in n:return 'compiled_output'
 if ext in {'.log','.pid','.wandb'} or n.startswith('events.out.tfevents'):return 'experiment_runtime'
 if ext in {'.zip','.tar','.tgz','.7z','.mp4','.avi','.mov','.bag','.safetensors','.npz','.npy','.pkl','.pickle'}:return 'media'
 if ext in {'.pth','.ckpt','.pt'}:return 'checkpoint'
 if ext in {'.json','.jsonl','.html'} and p.stat().st_size>10*2**20:return 'large_generated'
 return None
def walk(root):
 for base,ds,fs in os.walk(root,followlinks=False):
  base=Path(base)
  for d in list(ds):
   p=base/d;why=dir_reason(p)
   if why:exclude(p,why,'subtree');ds.remove(d)
   elif p.is_symlink():
    # Materialize only robot assets inside this workspace, never an environment.
    ds.remove(d);target=p.resolve()
    if str(target).startswith(str(SRC)+"/") and target.is_dir():
     links.append({'path':str(p.relative_to(SRC)),'target':str(target.relative_to(SRC)),'action':'materialized'})
     for b2,d2,f2 in os.walk(target):
      d2[:]=[v for v in d2 if not dir_reason(Path(b2)/v)]
      for f in f2:yield Path(b2)/f,p/Path(b2).relative_to(target)/f
    else:exclude(p,'special_file')
  for f in fs:yield base/f,base/f
def copy(p,logical,dest):
 if not p.is_file():exclude(logical,'special_file');return
 data=p.read_bytes()
 if SECRET.search(data):exclude(logical,'secret_pattern');return
 h=hashlib.sha256(data).hexdigest()
 dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists() or dest.read_bytes()!=data:dest.write_bytes(data)
 dest.chmod(0o775 if p.stat().st_mode & stat.S_IXUSR else 0o664)
 included.append({'source':str(logical.relative_to(SRC)),'destination':str(dest.relative_to(OUT)),'bytes':len(data),'sha256':h})

# Keep archived VBC manifests, exact trained assets, and relocated launchers intact.
# The current live workspace has its own explicitly named snapshot below it.
for r in ROOTS:
 root=SRC/r
 target=OUT/'low-level'/r
 if r=='vbc-as2piper':target=target/'workspace-current'
 candidates=[]
 if r=='grasp-pose':
  raw=subprocess.check_output(['git','-C',str(root),'ls-files','--cached','--others','--exclude-standard','-z'])
  allowed={x.decode() for x in raw.split(b'\0') if x}
 else:allowed=None
 for p,logical in walk(root):
  rel=logical.relative_to(root)
  why=file_reason(p)
  if allowed is not None and str(rel) not in allowed:why=why or 'grasp_ignore'
  if why=='checkpoint' and allowed is None and re.fullmatch(r'model_\d+\.pt',p.name):
   key=str(p.parent);n=int(p.stem.split('_')[-1])
   if key not in models or n>models[key][0]:models[key]=(n,p,logical,target/rel)
  if why:exclude(logical,why);continue
  candidates.append((p,logical,target/rel))
 for p,logical,dest in candidates:copy(p,logical,dest)
 print(r,'included',sum(x['destination'].startswith('low-level/'+r+'/') for x in included),flush=True)
for n,p,logical,dest in models.values():
 excluded[:]=[x for x in excluded if x['path']!=str(logical.relative_to(SRC))]
 copy(p,logical,dest)
exclude(SRC/'codex-home','private_home','subtree')
exclude(SRC/'venv-mujoco38','environment','subtree')
exclude(SRC/'write-test.txt','empty_test')
docs=OUT/'low-level/_workspace-publication';docs.mkdir(exist_ok=True)
(docs/'included-files.json').write_text(json.dumps(included,ensure_ascii=False,indent=2)+'\n')
(docs/'excluded-paths.json').write_text(json.dumps({'scope_note':'subtree는 해당 디렉터리의 모든 하위 파일을 포함한다. 비공개 홈/환경 내부는 개별 열람하지 않았다.','reasons':REASONS,'excluded':excluded,'materialized_links':links},ensure_ascii=False,indent=2)+'\n')
(docs/'prepare_snapshot.py').write_bytes(Path(__file__).read_bytes())
counts=collections.Counter(x['reason'] for x in excluded)
summary={'source_root':str(SRC),'base_commit':subprocess.check_output(['git','-C',str(OUT),'rev-parse','HEAD']).decode().strip(),'included_files':len(included),'included_bytes':sum(x['bytes'] for x in included),'excluded_entries_by_reason':dict(counts),'selected_latest_models':len(models),'source_modified':False}
(docs/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
