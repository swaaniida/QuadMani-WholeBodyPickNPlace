from pathlib import Path
import os,json,hashlib,collections,re,shutil

os.umask(0o002)
src=Path('/data/team/users/suhwan')
r=src/'vbc-as2piper/github-export-tools/publish-20261205'
d=r/'low-level/_workspace-publication'
plan=json.loads(Path('/tmp/suhwan-compared-checkpoints-plan.json').read_text())
rows=json.loads((d/'included-files.json').read_text())
excluded=json.loads((d/'excluded-paths.json').read_text())
existing={x['source'] for x in rows};added=[]
for name,evidence in sorted(plan['references'].items()):
 if name in existing:continue
 p=src/name
 dest=r/'low-level'/name
 if name.startswith('vbc-as2piper/'):
  dest=r/'low-level/vbc-as2piper/workspace-current'/Path(name).relative_to('vbc-as2piper')
 data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);dest.chmod(0o664)
 if hashlib.sha256(dest.read_bytes()).hexdigest()!=h:raise RuntimeError('copy mismatch: '+name)
 row={'source':name,'destination':str(dest.relative_to(r)),'bytes':len(data),'sha256':h,'retention_reason':'comparison_evaluation_or_initialization_reference'}
 rows.append(row);added.append(dict(row,evidence=evidence))
selected={x['source'] for x in added}
excluded['excluded']=[x for x in excluded['excluded'] if x['path'] not in selected]
reason='최종본·비교/평가 참조·공통 초기화로 선별되지 않은 중간 체크포인트 또는 별도 다운로드 가중치; 원본은 로컬 보존'
excluded['reasons']['checkpoint']=reason
(d/'included-files.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(d/'excluded-paths.json').write_text(json.dumps(excluded,ensure_ascii=False,indent=2)+'\n')
report={'selection_policy':plan['selection_policy'],'metadata_files_scanned':plan['metadata_files_scanned'],'note':'Hash/inventory-only references were excluded. Bare filenames were narrowed to named runs or the enclosing project variant where possible; unresolved basename references are conservatively retained. The original published VBC checkpoints are unchanged.','additional_checkpoints':len(added),'additional_bytes':sum(x['bytes'] for x in added),'checkpoints':added}
(d/'checkpoint-retention.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
summary=json.loads((d/'summary.json').read_text());summary['included_files']=len(rows);summary['included_bytes']=sum(x['bytes'] for x in rows);summary['additional_comparison_checkpoints']=len(added);summary['excluded_entries_by_reason']=dict(collections.Counter(x['reason'] for x in excluded['excluded']))
(d/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
f=d/'README_KO.md';text=f.read_text();text=re.sub(r'선별 파일 [\d,]+개, 원본 바이트 [\d,]+\.',f"선별 파일 {len(rows):,}개, 원본 바이트 {summary['included_bytes']:,}.",text)
text=text.replace('학습 체크포인트는 각 run 디렉터리의 마지막 `model_N.pt`를 선별했다.',f"학습 체크포인트는 각 run의 마지막 `model_N.pt` 65개에 더해, 비교·평가 및 공통 초기화 참조가 확인된 {len(added)}개를 추가 보존했다. 10k·20k·30k·45k 비교와 28k·40.6k·43.4k 선정 후보 등이 포함되며, 이미 포함된 마지막 모델과 중복 계산하지 않는다. 추가 모델별 경로·SHA256·참조 근거는 [checkpoint-retention.json](checkpoint-retention.json)에 기록했다. 목록/보존 hash에 등장한다는 이유만으로 비교 모델로 간주하지 않았으며, 파일명만 남은 참조는 보수적으로 보존했다.")
text=re.sub(r'\| `checkpoint` \| [\d,]+ \|[^\n]+',f"| `checkpoint` | {summary['excluded_entries_by_reason']['checkpoint']:,} | {reason} |",text)
counts=collections.Counter(x['source'].split('/')[0] for x in rows)
for name,count in counts.items():
 text=re.sub(r'\| `'+re.escape(name)+r'/` \| [\d,]+ \|',f'| `{name}/` | {count:,} |',text)
f.write_text(text)
for p in [r/'low-level/vbc-legacy/WORKSPACE_SNAPSHOT.md']:
 text=p.read_text().replace('last model_N.pt per run','last model_N.pt per run plus referenced comparison/initialization checkpoints');p.write_text(text)
shutil.copyfile(__file__,d/'retain_compared_checkpoints.py')
print(json.dumps({'additional_checkpoints':len(added),'additional_bytes':report['additional_bytes'],'total_source_files':len(rows),'copy_hash_mismatches':[]},indent=2))
