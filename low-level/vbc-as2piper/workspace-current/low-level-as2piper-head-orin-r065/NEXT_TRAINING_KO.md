# 다음 학습 준비 상태

원본: low-level-as2piper-head-orin-deploy. 기존 코드/45k checkpoint 보존. 체크포인트/실험/로그/검증 아카이브/빌드 캐시는 복제하지 않음. 로봇 자산, 코드, 로컬 의존성은 독립 복사.

적용: EE 반경 [0.35,0.80] → [0.35,0.65]m. 연동 높이 상한 약1.0192234m. 중심/고도각/좌우각/방향식/Gain/70N/0.18m/Gait/DR/Observation/PPO 유지.

새 정지 feet penalty는 scale 검토 단계이며 아직 reward 등록/활성화하지 않음. 권장 scale -4.0 (양의 발 높이 L2 norm을 reward 함수가 반환하고 scales에 음수 적용). 아래 보고서 검토 후 정확한 지면 간격 계산 경로와 함께 적용할 것. 현재 run 스크립트를 실행하면 새 penalty 없이 학습되므로 최종 학습용으로 실행하지 말 것.

근거: FOOT_HEIGHT_SCALE_KO.md, foot_height_scale.json. 복제/설정 검증: COPY_PROVENANCE.json 및 R065_CONFIG.diff. 학습 미실행.
