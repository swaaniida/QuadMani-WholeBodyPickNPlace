set -e; umask 0002; V=/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/visuals
for f in stand walk; do for e in mp4 png; do install -m 664 /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/vid/q/compare_$f.$e $V/compare_v_v3_v4_$f.$e; done; done
python3 - <<'P'
p='/data/team/users/suhwan/vbc-as2piper/github-export-tools/backup-as2rebot/README_KO.md'; s=open(p).read(); a='| V4 seed 2 | `6nu87jl8` | `558e2d70` |\n'; assert s.count(a)==1
if 'diag_V4_delay6k' not in s: s=s.replace(a,a+'| `diag_V4_delay6k` (예정: V4 seed 1의 6,000회에서 지연 학습 시험, 12/31 15시쯤 시작) | 시작 뒤 기록 | `b5f2dbb6` |\n'); open(p,'w').write(s)
P
