from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
font=ROOT/'reports/ee_ground_compare_20261114/viewer/vendor/fonts/NotoSansKR-Medium.ttf';font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
for label,folder,color in [('이전 200N 45k','reports/ee_ground_compare_20261114/data_final','#267cb5'),('현재 70N 45k','reports/policy_replay_compare_20261118/current_ground64','#e1812b')]:
 z=np.load(ROOT/folder/'states.npz');t=z['time'];q=z['q'][:,3,12:18];e=(z['target'][:,3]-z['ee'][:,3])*100
 axes[0].plot(t,e[:,0],label=label,color=color,lw=1.4);axes[1].plot(t,np.degrees(q[:,3]),color=color,lw=1.4);axes[2].plot(t,np.degrees(q[:,4]),color=color,lw=1.4)
for ax in axes:ax.grid(alpha=.2);ax.axvspan(54,57,color='#81a6c8',alpha=.15)
axes[0].legend();axes[0].set_ylabel('목표−실제 X (cm)');axes[0].set_title('같은 지면 고정 목표에서도 남는 전방 오차와 손목 자세\n대표 환경 1개씩 · 푸른 영역: 목표를 멈춘 54~57초')
axes[1].set_ylabel('팔 4번 관절 (°)');axes[1].axhline(100,color='#777',ls='--',lw=.8);axes[1].axhline(-100,color='#777',ls='--',lw=.8)
axes[2].set_ylabel('팔 5번 관절 (°)');axes[2].axhline(0,color='#777',ls='--',lw=.8);axes[2].set_xlabel('시간 (초)')
fig.tight_layout();fig.savefig(OUT/'signed_offset_wrist.png',dpi=150);plt.close(fig)
m=json.loads((OUT/'fixed_base_physx.json').read_text());variants=['native400_slew3','native400_no_slew_old_velocity5','camera_removed400_slew3','alternate_ik_seed400_slew3','kp800_slew3'];labels=['현재 제어 400/40','이전 속도제한·필터','카메라 제거','다른 IK 해에서 시작','Kp 800 진단']
fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(variants));width=.36
for j,(pose,color,label) in enumerate([('previous_pose','#267cb5','이전 몸통·팔 자세'),('current_pose','#e1812b','현재 몸통·팔 자세')]):
 values=[next(r['mean_error_cm'] for r in m['summary_last4s'] if r['pose']==pose and r['variant']==v) for v in variants];bars=ax.bar(x+(j-.5)*width,values,width,color=color,label=label)
 for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.035,f'{value:.2f}',ha='center',fontsize=10)
ax.set_xticks(x,labels);ax.set_ylabel('EE 평균 위치 오차 (cm)');ax.set_ylim(0,3.2);ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_title('고정 베이스 PhysX 대조 시험 — 같은 목표, 정책·학습 없이 재현\n12초 중 마지막 4초 · 진단용 변경이며 학습 설정 미적용')
fig.tight_layout();fig.savefig(OUT/'fixed_base_control_comparison.png',dpi=150);plt.close(fig)
print('Plots saved.')
