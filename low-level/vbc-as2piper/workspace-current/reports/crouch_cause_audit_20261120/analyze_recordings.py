from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
font=FontProperties(fname=str(ROOT/'reports/ee_ground_compare_20261114/viewer/vendor/fonts/NotoSansKR-Medium.ttf'))
plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
from matplotlib import font_manager
font_manager.fontManager.addfont(font.get_file())
summary=[]
scenarios=[('ground64','reports/ee_ground_compare_20261114/data_final','reports/policy_replay_compare_20261118/current_ground64'),('motion36','reports/ee_locomotion_vy0_compare_20261114/data_final','reports/policy_replay_compare_20261118/current_motion36')]
for scenario,old,new in scenarios:
 datasets=[np.load(ROOT/folder/'states.npz') for folder in [old,new]]
 for it in [20000,30000,45000]:
  j=[10000,20000,30000,45000].index(it)
  if scenario=='ground64':
   assert np.max(np.abs(datasets[0]['target'][:,j]-datasets[1]['target'][:,j]))<1e-5
   assert np.max(np.abs(datasets[0]['target_quat'][:,j]-datasets[1]['target_quat'][:,j]))<1e-5
  for label,z in zip(['previous200N','current70N'],datasets):
   t=z['time'];x,y,qz,w=z['root'][:,j,3:7].T;pitch=np.degrees(np.arcsin(np.clip(2*(w*y-qz*x),-1,1)))
   for segment,mask in [('all',t>=2),('ground',(t>=2)&(z['target'][:,j,2]<=.16)),('deepground',(t>=2)&(z['target'][:,j,2]<=.04))]:
    summary.append({'scenario':scenario,'iteration':it,'model':label,'segment':segment,'replicas':1,'pitch_nose_down_mean_deg':float(pitch[mask].mean()),'pitch_nose_down_p95_deg':float(np.quantile(pitch[mask],.95)),'body_height_mean_m':float(z['root'][mask,j,2].mean()),'EE_error_cm':float(z['position_error'][mask,j].mean()*100)})
 if scenario=='ground64':
  fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
  for label,z,color in zip(['이전 200N 45k','현재 70N 45k'],datasets,['#2878b5','#e27b26']):
   j=3;t=z['time'];x,y,qz,w=z['root'][:,j,3:7].T;pitch=np.degrees(np.arcsin(np.clip(2*(w*y-qz*x),-1,1)))
   for ax,data in zip(axes,[pitch,z['root'][:,j,2]*100,z['position_error'][:,j]*100]):ax.plot(t,data,label=label,color=color,lw=1.5)
  for ax in axes:ax.grid(alpha=.2);ax.legend(loc='upper right');ax.axvspan(12,60,color='#bdccd7',alpha=.12)
  axes[0].set_ylabel('전방 기울기 (°)');axes[1].set_ylabel('몸통 높이 (cm)');axes[2].set_ylabel('EE 위치 오차 (cm)');axes[2].set_xlabel('시간 (초)')
  axes[0].set_title('같은 지면 고정 EE 궤적 — 시연 대표 환경 각 1개, 25Hz\n회색 영역: 바닥 접근·이동 구간',fontproperties=font)
  fig.tight_layout();fig.savefig(OUT/'recorded_pitch_height_45k.png',dpi=150);plt.close(fig)
(OUT/'recorded_pose_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps([r for r in summary if r['iteration']==45000 and r['segment']=='ground'],indent=2))
