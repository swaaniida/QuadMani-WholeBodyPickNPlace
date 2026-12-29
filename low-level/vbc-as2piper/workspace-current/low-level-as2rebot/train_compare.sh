#!/usr/bin/env bash
# Comparison runs, one after another. Run again after an interruption: finished runs are skipped, others resume.
# Usage: ./train_compare.sh [online|offline|disabled]      Subset: JOBS="W:1 B0:1" ./train_compare.sh online
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -f num_envs.local ] || { echo "Run ./gpu_check.sh first"; exit 1; }
N=$(cat num_envs.local); W="${1:-offline}"; ITER="${ITERATIONS:-5000}"; mkdir -p runs
for job in ${JOBS:-W:1 C:1 B0:1 C:2 B0:2 A2:1 A4:1 A1:1 A3:1}; do
  set -- ${job/:/ }; name="cmp_$1_seed$2"; init=(); last=$ITER
  [ "$1" = W ] && { init=(--init-checkpoint checkpoints/piper70N_45000.pt); last=$((45000 + ITER)); }
  [ -f "runs/$name/model_$last.pt" ] && { echo "skip $name (finished)"; continue; }
  echo "$(date '+%F %T') start $name"
  if ls "runs/$name"/model_*.pt >/dev/null 2>&1; then ./run.sh --mode train --resume "runs/$name" --wandb "$W" >> "runs/$name.log" 2>&1
  else
    [ -d "runs/$name" ] && mv "runs/$name" "runs/${name}_empty_$(date +%s)"
    ./run.sh --mode train --preset "${1/W/C}" "${init[@]}" --seed "$2" --num-envs "$N" --iterations "$ITER" --wandb "$W" --name "$name" >> "runs/$name.log" 2>&1
  fi
done
# Every policy is measured with and without the one-step action delay: W was trained with it, 5000-iteration runs without it.
for test in "0 0" "0 1" "1 0" "1 1"; do set -- $test
  ./run.sh --mode evaluate --eval-payload $1 --delay $2 --checkpoint runs/cmp_*_seed? | grep -aE '^(EVAL|case|stand|forward|backward|turn)' | tee "runs/compare_${1}kg_delay$2.txt"
done
