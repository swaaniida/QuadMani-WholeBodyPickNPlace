"""Merge exact recorded geometry/poses; retain old/current20k/30k/45k in a two-row three-column grid."""
import json,copy,hashlib,sys,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
OLDVIEW=ROOT/'reports/ee_ground_compare_20261114/viewer';VIEW=OLDVIEW/'comparison_20261118'
VIEW.mkdir(exist_ok=True)
labels=[f'{name} · {it:,}' for name in ['이전 200N','현재 70N'] for it in [20000,30000,45000]]
receipts={}
for scenario in ['ground64','motion36_vy0']:
 oldfolder=OLDVIEW if scenario=='ground64' else OLDVIEW/'datasets/motion36_vy0'
 newfolder=OUT/('export_ground64' if scenario=='ground64' else 'export_motion36')
 a=json.loads((oldfolder/'manifest.json').read_text());b=json.loads((newfolder/'manifest.json').read_text())
 assert a['frames']==b['frames'] and a['signalStride']==b['signalStride'] and a['knots']==b['knots']
 assert a.get('velocitySegments')==b.get('velocitySegments')
 a.setdefault('movingCommands',False);a.setdefault('fixedVyZero',True)
 folder=VIEW/'datasets'/scenario;folder.mkdir(parents=True,exist_ok=True)
 names=list(a['bodyNames'])
 for n in b['bodyNames']:
  if n not in names:names.append(n)
 m=copy.deepcopy(a);m.update(iterations=[20000,30000,45000]*2,labels=labels,bodies=len(names),bodyNames=names,massKg=a['massKg'],massKgByModel=[a['massKg']]*3+[b['massKg']]*3,modelVersion='previous200N_vs_current70N_20k30k45k_2x3',metrics={})
 pb=(oldfolder/'positions.bin').read_bytes(); ib=(oldfolder/'indices.bin').read_bytes()
 npb=(newfolder/'positions.bin').read_bytes();nib=(newfolder/'indices.bin').read_bytes()
 m['meshes']=copy.deepcopy(a['meshes'])
 for item in b['meshes']:
  v=copy.deepcopy(item);v['positionOffset']+=len(pb);v['indexOffset']+=len(ib);m['meshes'].append(v)
 m['geoms']=[]
 for data,slots,meshbase in [(a,[0,1,2],0),(b,[3,4,5],len(a['meshes']))]:
  for g in data['geoms']:
   v=copy.deepcopy(g);v['body']=names.index(data['bodyNames'][g['body']]);v['slots']=slots
   if v['kind']=='mesh':v['mesh']+=meshbase
   m['geoms'].append(v)
 poses=np.zeros((a['frames'],6,len(names),7),dtype='<f4');poses[:,:,:,6]=1
 oldposes=np.fromfile(oldfolder/'poses.bin',dtype='<f4').reshape(a['frames'],4,a['bodies'],7)
 newposes=np.fromfile(newfolder/'poses.bin',dtype='<f4').reshape(b['frames'],4,b['bodies'],7)
 for j,k in enumerate([1,2,3]):
  for src,n in enumerate(a['bodyNames']):poses[:,j,names.index(n)]=oldposes[:,k,src]
 for j,k in enumerate([1,2,3],start=3):
  for src,n in enumerate(b['bodyNames']):poses[:,j,names.index(n)]=newposes[:,k,src]
 osig=np.fromfile(oldfolder/'signals.bin',dtype='<f4').reshape(a['frames'],4,a['signalStride'])
 nsig=np.fromfile(newfolder/'signals.bin',dtype='<f4').reshape(b['frames'],4,b['signalStride'])
 signals=np.concatenate([osig[:,1:4],nsig[:,1:4]],axis=1)
 if not a['movingCommands']:
  assert np.max(np.abs(signals[:,:,3:6]-signals[:,0:1,3:6]))<1e-5
 if a['movingCommands']:
  off=a['signalOffsets']['commands'];assert np.array_equal(signals[:,:,off:off+3],np.repeat(signals[:,0:1,off:off+3],6,axis=1))
 m['videoEnvs']=list(range(6));m['resetEvents']=[]
 for j,(data,k) in enumerate([(a,1),(a,2),(a,3),(b,1),(b,2),(b,3)]):
  for event in data['resetEvents']:
   if event['env']==data['videoEnvs'][k]:m['resetEvents'].append(dict(event,env=j,modelLabel=labels[j]))
  m['metrics'][labels[j]]=data['metrics'][str(data['iterations'][k])]
 m.update(positionBytes=len(pb)+len(npb),indexBytes=len(ib)+len(nib),poseBytes=poses.nbytes,signalBytes=signals.nbytes,maxNonresetTcpFkError=max(a['maxNonresetTcpFkError'],b['maxNonresetTcpFkError']))
 (folder/'positions.bin').write_bytes(pb+npb);(folder/'indices.bin').write_bytes(ib+nib);poses.tofile(folder/'poses.bin');signals.tofile(folder/'signals.bin');(folder/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
 receipts[scenario]={'duration':m['duration'],'frames':m['frames'],'labels':labels,'same_trajectory_knots':True,'same_velocity_segments':True,'geometry_per_model':True,'max_tcp_fk_error_m':m['maxNonresetTcpFkError'],'metrics':m['metrics']}
# Add a versioned entry page, without replacing the previous server root/index.
html=(OLDVIEW/'index.html').read_text().replace('./vendor/','../vendor/')
html=html.replace('<title>AS2 · PiPER 바닥 EE 동작 3D 비교</title>','<title>이전 200N / 현재 70N 정책 비교</title>')
html=html.replace('EE + 보행 명령 · 3D 재생','이전 200N / 현재 70N · 3D 비교')
html=html.replace('<option value="motion36_lateral">이전 좌우 명령 시험 · 보관</option>','')
start=html.index('<select id="checkpoint"');end=html.index('</select>',start)+len('</select>')
html=html[:start]+'<select id="checkpoint" aria-label="모델">'+''.join(f'<option value="{j}"'+(' selected' if j==5 else '')+'>'+v+'</option>' for j,v in enumerate(labels))+'</select>'+html[end:]
html=html.replace('id="follow">','id="follow" checked>')
html=html.replace('바닥 EE에는 학습 범위를 벗어난 평가가 포함됩니다.','동일 trajectory · 이전 200N 20k/30k/45k와 현재 70N 20k/30k/45k.<br>위: 이전 학습 / 아래: 현재 학습 · 열: 20k / 30k / 45k.<br>각 모델 학습 당시 형상 사용. 이전 모델에는 학습 밖 바닥 목표 포함. 실패 reset도 그대로 표시합니다.')
html=html.replace('./viewer_vy0.js','./viewer.js?v=20261118')
html=html.replace('class="single"','')
html=html.replace('grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr','grid-template-columns:repeat(3,minmax(0,1fr));grid-template-rows:1fr 1fr')
html=html.replace('4개 동시 비교','6개 동시 비교')
(VIEW/'index.html').write_text(html)
js=(OLDVIEW/'viewer_vy0.js').read_text().replace('compare=false','compare=true',1)
js=js.replace("const scenarioKey=requestedScenario==='ground64'?'ground64':requestedScenario==='motion36_lateral'?'motion36_lateral':'motion36_vy0';","const scenarioKey=requestedScenario==='ground64'?'ground64':'motion36_vy0';")
js=js.replace("ground64:'./manifest.json',motion36_lateral:'./datasets/motion36/manifest.json',motion36_vy0:'./datasets/motion36_vy0/manifest.json'","ground64:'./datasets/ground64/manifest.json',motion36_vy0:'./datasets/motion36_vy0/manifest.json'")
js=js.replace('for(const item of manifest.geoms){','for(const item of manifest.geoms){\n  if(item.slots && !item.slots.includes(j))continue;')
js=js.replace('selected=3','selected=5',1).replace('frame*4+j','frame*manifest.iterations.length+j').replace('f*4+j','f*manifest.iterations.length+j').replace('j<4','j<manifest.iterations.length').replace('4개 동시 비교','6개 동시 비교')
js=js.replace('${manifest.iterations[j].toLocaleString()} iteration','${manifest.labels[j]} iteration')
js=js.replace('${manifest.massKg.toFixed(3)}kg','이전 ${manifest.massKgByModel[0].toFixed(3)}kg / 현재 ${manifest.massKgByModel[3].toFixed(3)}kg')
# Treat transparent materials, do not introduce synthetic new-policy geometry on old policies.
(VIEW/'viewer.js').write_text(js)
(OUT/'build.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2))
print(json.dumps(receipts,ensure_ascii=False,indent=2))
