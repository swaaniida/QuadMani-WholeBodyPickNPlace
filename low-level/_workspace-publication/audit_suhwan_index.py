from pathlib import Path
import subprocess,json,hashlib,re,os
r=Path(Path('/tmp/suhwan-publish-path').read_text().strip())
d=r/'low-level/_workspace-publication'
rows=json.loads((d/'included-files.json').read_text())
raw=subprocess.check_output(['git','-C',str(r),'ls-files','--stage','-z'])
index={}
for line in raw.split(b'\0'):
 if not line:continue
 info,name=line.split(b'\t',1);mode,oid,stage=info.decode().split()
 index[name.decode()]=(mode,oid)
changed=subprocess.check_output(['git','-C',str(r),'diff','--cached','--name-only','-z']).split(b'\0')
changed=[s.decode() for s in changed if s]
missing=[row['destination'] for row in rows if row['destination'] not in index]
old_vbc_changes=[n for n in changed if n.startswith('low-level/vbc-as2piper/') and not n.startswith('low-level/vbc-as2piper/workspace-current/')]
objects=list(dict.fromkeys(oid for mode,oid in index.values()))
proc=subprocess.Popen(['git','-C',str(r),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
secret=re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}')
findings=[];large=[];payloads={}
for oid in objects:
 proc.stdin.write((oid+'\n').encode());proc.stdin.flush()
 header=proc.stdout.readline().decode().split();size=int(header[2]);data=proc.stdout.read(size);proc.stdout.read(1)
 if secret.search(data):findings.append(oid)
 if size>=50*2**20:large.append({'oid':oid,'bytes':size})
 if data.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
  m=re.search(rb'oid sha256:([a-f0-9]{64})',data)
  if m:payloads[oid]=m.group(1).decode()
proc.stdin.close();proc.wait()
mismatches=[];lfs_files=0
for row in rows:
 dest=row['destination']
 if dest not in index:continue
 mode,oid=index[dest]
 if mode=='160000':mismatches.append({'path':dest,'reason':'unexpected nested gitlink'})
 if oid in payloads:
  lfs_files+=1
  if payloads[oid]!=row['sha256']:mismatches.append({'path':dest,'reason':'LFS oid mismatch'})
new_oids={index[n][1] for n in changed if n in index}
existing_large=[x for x in large if x['oid'] not in new_oids]
large=[x for x in large if x['oid'] in new_oids]
report=json.loads((d/'validation.json').read_text())
report.update({'staged_paths':len(changed),'indexed_missing_source_files':missing,'unexpected_archived_vbc_changes':old_vbc_changes,'new_snapshot_lfs_files':lfs_files,'new_snapshot_lfs_oid_mismatches':mismatches,'index_secret_signature_objects':findings,'non_lfs_objects_at_least_50MiB':large,'existing_large_non_lfs_objects_preserved':existing_large})
(d/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if missing or old_vbc_changes or mismatches or findings or large:raise SystemExit(1)
