"""Create report figures from the existing eight-trial flat evaluations."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
font_manager.fontManager.addfont(str(OUT/'assets/NotoSansKR-Medium.ttf'))
plt.rcParams.update({'font.family':'Noto Sans KR','font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path'})
conditions = [('직진','stability_flat_force_arrow_20261110'),('전진 + 회전','stability_flat_force_arrow_turning_20261110')]
robots = [('AS2 + PiPER + Orin64','loaded','#276CB3'),('AS2 단독','as2','#DF8429')]
specs = [('xy','속도 추종 오차','XY 속도 RMSE (m/s)',3),('tilt','몸통의 최대 기울기','회차별 최대 기울기 (°)',2),('pulse','130 N 외력에 대한 반응','외력 중 최고 XY 속도 오차 (m/s)',3)]
values={}; rows=[]; evidence=[]
for cond,d in conditions:
 for label,r,_ in robots:
  p=ROOT/d/r
  trials=list(csv.DictReader((p/'trials.csv').open()))
  events=list(csv.DictReader((p/'force_event_response.csv').open()))
  cfg=json.loads((p/'config.json').read_text())
  xy=np.array([float(t['velocity_xy_rmse_mps']) for t in trials]); tilt=np.array([float(t['tilt_max_deg']) for t in trials])
  pulse=np.array([np.mean([float(e['peak_xy_velocity_error_during_pulse_mps']) for e in events if int(e['trial'])==int(t['trial']) and float(e['requested_force_N'])==130]) for t in trials])
  values[cond,r]={'xy':xy,'tilt':tilt,'pulse':pulse}
  item={'조건':cond,'모델':label,'생존':f"{sum(t['survived']=='True' for t in trials)}/{len(trials)}"}
  for key,*_ in specs:
   v=values[cond,r][key];item[key+'_mean']=float(v.mean());item[key+'_sd']=float(v.std(ddof=1))
  rows.append(item)
  evidence.append({'condition':cond,'robot':r,'config':str(p/'config.json'),'checkpoint_sha256':cfg['checkpoint_sha256'],'mass_kg':cfg['mass_kg'],'applied_events':sum(e['applied']=='True' for e in events),'requested_events':len(events)})
fig,axs=plt.subplots(1,3,figsize=(14,5.8))
fig.subplots_adjust(left=.065,right=.985,bottom=.22,top=.70,wspace=.33)
fig.text(.065,.94,'평지 보행 안정성 비교',fontsize=22,weight='bold',color='#152438')
fig.text(.065,.88,'직진 및 전진·회전 중 동일한 좌우 외력을 적용한 결과',fontsize=13,color='#35485C')
handles=[]
for ax,(key,title,ylabel,digits) in zip(axs,specs):
 x=np.arange(2);w=.32;tops=[]
 for j,(label,r,color) in enumerate(robots):
  v=[values[c,r][key] for c,_ in conditions];means=np.array([a.mean() for a in v]);sd=np.array([a.std(ddof=1) for a in v]);pos=x+(j-.5)*w
  b=ax.bar(pos,means,w,color=color,label=label,zorder=3,yerr=sd,capsize=4,error_kw={'elinewidth':1.2,'capthick':1.2,'ecolor':'#26384B'})
  tops.extend(means+sd)
  for xx,m,s in zip(pos,means,sd):ax.annotate(f'{m:.{digits}f}',(xx,m+s),xytext=(0,6),textcoords='offset points',ha='center',fontsize=11,color='#172737')
  if key=='xy':handles.append(b)
 ax.set_title(title,fontsize=14,pad=14,weight='bold');ax.set_ylabel(ylabel,fontsize=10)
 ax.set_xticks(x,[c for c,_ in conditions]);ax.set_ylim(0,max(tops)*1.22);ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE3E9',linewidth=.7)
 ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#9AA8B5');ax.tick_params(colors='#35485C')
 ax.text(.5,-.21,'낮을수록 좋음',transform=ax.transAxes,ha='center',fontsize=10,color='#526578')
fig.legend(handles,[r[0] for r in robots],loc='upper left',bbox_to_anchor=(.06,.825),frameon=False,ncol=2,fontsize=11)
fig.text(.065,.075,'모든 조건 생존 8/8회  |  막대: 8회 평균, 오차막대: 회차 간 표준편차',fontsize=10,color='#35485C')
fig.text(.065,.035,'전진 0.3 m/s · 회전 시 yaw 0.6 rad/s · 외력 70–130 N, 0.18초씩 8회 · 평지 마찰계수 0.6',fontsize=10,color='#526578')
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'flat_stability_report_ko.{ext}',dpi=300,facecolor='white')
with (OUT/'report_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'sources.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
text=['# 평지 보행 안정성 비교','', '직진 및 전진·회전 중 동일한 world-Y 좌우 외력에 대한 각 정책의 결과다. 각 조건·모델별 반복은 8회이며 모두 생존했다.','', '| 조건 | 모델 | 생존 | 속도 RMSE (m/s) | 최대 기울기 (°) | 130 N 외력 중 최고 속도 오차 (m/s) |','|---|---|---:|---:|---:|---:|']
for row in rows:
 text.append('| '+ ' | '.join([row['조건'],row['모델'],row['생존']]+[f"{row[k+'_mean']:.3f} ± {row[k+'_sd']:.3f}" for k,*_ in specs])+' |')
text += ['', '수치는 평균 ± 회차 간 표준편차이다. 최대 기울기는 각 회차 측정 구간에서 얻은 최대값이며, 130 N 반응은 회차별 두 130 N 펄스의 최고 오차를 평균한 뒤 8회에 걸쳐 집계했다.', '', '전체 속도 RMSE와 최대 기울기는 안정화 이후 4–18초 구간에서 계산했다. 속도 RMSE는 명령과 실제 몸통 XY 속도의 벡터 차이를 사용한다. 외력 반응은 해당 펄스 적용 구간의 XY 속도 오차다.', '', 'PiPER+Orin 구성은 두 조건 모두 속도 오차와 130 N 외력 반응이 작았다. 최대 기울기는 직진에서 PiPER+Orin 구성이 작고, 전진·회전에서는 AS2 단독이 작았다.', '', '두 모델은 각각의 정책을 사용했고 질량도 약 23.33 kg과 17.64 kg으로 다르다. 같은 절대 외력을 적용했으므로 이 결과는 하드웨어와 정책을 합친 시스템 비교이며, 질량 증가만의 효과로 해석할 수 없다.', '', '원자료 경로와 체크포인트 해시는 sources.json에 저장했다. 재생성: `python make_report.py` (현재 폴더 기준).']
(OUT/'REPORT.md').write_text('\n'.join(text)+'\n')
print('Created PNG, PDF, SVG, metrics and report:',OUT)
