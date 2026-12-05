from pathlib import Path
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from functools import partial
import os,json,re,gzip,base64,hashlib,threading,urllib.request,socket,subprocess,time
r=Path('/data/team/users/suhwan/vbc-as2piper/github-export-tools/publish-20261205');d=r/'low-level/_workspace-publication';viewer=r/'low-level/vbc-as2piper/workspace-current/reports/ee_ground_compare_20261114/viewer'
class Refs(HTMLParser):
 def __init__(self):super().__init__();self.refs=[]
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k in ('src','href') and v and not v.startswith(('data:','#')):self.refs.append(v)
offline=[]
for f in sorted(viewer.rglob('*offline.html')):
 text=f.read_text();refs=Refs();refs.feed(text)
 match=re.search(r'<script type="application/json" id="offline-assets">(.*?)</script>',text,re.S)
 assert match,str(f)
 pack=json.loads(match.group(1));checked=0
 for h,encoded in pack['blobs'].items():
  data=gzip.decompress(base64.b64decode(encoded));assert hashlib.sha256(data).hexdigest()==h;checked+=1
 for scenario in pack['scenarios'].values():
  for name,h in scenario['files'].items():assert h in pack['blobs']
 assert not refs.refs,refs.refs
 offline.append({'path':str(f.relative_to(r)),'bytes':f.stat().st_size,'embedded_blob_hashes_verified':checked,'scenarios':list(pack['scenarios']),'external_src_href_references':refs.refs})
 print('offline_verified',str(f.relative_to(viewer)),flush=True)
manifests=[]
for f in viewer.rglob('manifest.json'):
 m=json.loads(f.read_text());assets={}
 for filename,key in [('positions.bin','positionBytes'),('indices.bin','indexBytes'),('poses.bin','poseBytes'),('signals.bin','signalBytes')]:
  p=f.parent/filename;assert p.is_file(),str(p)
  if key in m:assert p.stat().st_size==m[key],str(p)
  assets[filename]=p.stat().st_size
 manifests.append({'path':str(f.relative_to(r)),'assets':assets})
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(viewer)));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();checks=[]
try:
 for name in ['index.html','comparison_20261118/index.html','viewer_vy0.js','vendor/three/three.module.js','vendor/fonts/NotoSansKR-Medium.ttf','datasets/motion36_vy0/manifest.json','datasets/motion36_vy0/poses.bin','comparison_20261118/datasets/current_motion36/manifest.json']:
  p=viewer/name
  if not p.exists():
   if name.startswith('comparison_20261118/datasets/'):
    # Dataset names are taken from the actual comparison manifest layout.
    continue
   raise RuntimeError('HTTP dependency missing: '+name)
  req=urllib.request.Request('http://127.0.0.1:'+str(server.server_port)+'/'+name,method='HEAD')
  with urllib.request.urlopen(req,timeout=5) as response:assert response.status==200;checks.append({'path':name,'status':response.status,'bytes':int(response.headers['Content-Length'])})
finally:server.shutdown();server.server_close()
project=r/'low-level/grasp-pose/graspgenx-realsense';python=Path('/data/team/users/suhwan/grasp-pose/graspgenx-realsense/.venv-odometry/bin/python')
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
log=Path('/tmp/suhwan-grasp-viewer-check.log');status=None;proc=None
try:
 with log.open('w') as handle:
  proc=subprocess.Popen([str(python),'local_client/view_wrist_rig.py','--rig-only','--no-browser','--port',str(port)],cwd=project,env=env,stdout=handle,stderr=subprocess.STDOUT)
  deadline=time.monotonic()+45
  while time.monotonic()<deadline:
   if proc.poll() is not None:break
   try:
    with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as response:
     if response.status==200:status=200;break
   except Exception:time.sleep(.25)
finally:
 if proc is not None and proc.poll() is None:
  proc.terminate()
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
code=['visualization.py','view_temporal.py','view_temporal_dual.py','view_wrist_rig.py','view_saved.py','view_session.py','view_obb_replay.py','requirements.txt','requirements-temporal.txt','requirements-visualization.txt']
assert all((project/'local_client'/name).is_file() for name in code)
report={'offline_html':offline,'replay_manifests_verified':manifests,'static_viewer_http_checks':checks,'grasp_visualization':{'entry_points_preserved':code,'rig_only_server_http_status':status,'temporary_server_stopped':proc is not None and proc.poll() is not None,'existing_environment_used':str(python),'recorded_session_replay_tested':False,'gpu_or_camera_or_model_inference':False},'browser_webgl_render_tested':False,'existing_services_restarted':False}
(d/'visualization-preservation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'offline_html_verified':len(offline),'manifests_verified':len(manifests),'static_http_checks':len(checks),'grasp_rig_server_http':status},indent=2))
if status!=200:
 print(log.read_text()[-3000:]);raise SystemExit(1)
