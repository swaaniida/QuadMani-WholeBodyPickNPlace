#!/usr/bin/env bash
# While the comparison runs train: evaluate every 1000th checkpoint without exploration noise (nominal robot, flat, 0 kg).
# The checkpoint is copied to runs/mid/<run>/ first, so training folders are never written. Only one instance runs.
# Usage: ./tools/mid_eval.sh          Stop: touch runs/mid/STOP          Results: runs/mid/<run>/eval_*.json and W&B runs mideval_*
set -uo pipefail
umask 0002
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R="${RUNS:-runs}"; M="$R/mid"; EVERY="${EVERY:-1000}"; mkdir -p "$M"
export WANDB_ENTITY="${WANDB_ENTITY:-quadruped_capstone}"
SHARED="$PWD/../low-level-as2piper-head-orin-deploy/.wandb_deps"; [ -d "$SHARED" ] && export PYTHONPATH="$SHARED${PYTHONPATH:+:$PYTHONPATH}"
exec 9>"$M/.lock"; flock -n 9 || { echo "mid_eval is already running"; exit 1; }
tries() { cat "$1" 2>/dev/null || echo 0; }
while [ ! -e "$M/STOP" ]; do
  for ck in "$R"/cmp_*_seed?/model_*.pt; do
    [ -f "$ck" ] || continue
    name=$(basename "$(dirname "$ck")"); n=${ck##*model_}; n=${n%.pt}
    [ "$n" -gt 0 ] && [ $((n % EVERY)) -eq 0 ] || continue
    for d in ${DELAYS:-0 1}; do
      out="$M/$name/eval_model_${n}_flat_0kg_delay$d.json"; fail="$M/$name/failed_${n}_delay$d"
      [ -f "$out" ] && continue
      [ "$(tries "$fail")" -ge 2 ] && continue
      [ -e "$M/STOP" ] && break 3
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
      if [ -n "$free" ] && [ "$free" -lt 4000 ]; then echo "$(date '+%F %T') wait: only $free MiB of GPU memory free"; continue; fi
      mkdir -p "$M/$name"; [ -f "$M/$name/model_$n.pt" ] || cp "$ck" "$M/$name/model_$n.pt"
      echo "$(date '+%F %T') evaluate $name $n delay $d"
      if ./run.sh --mode evaluate --delay "$d" ${EVAL_ARGS:-} --checkpoint "$M/$name/model_$n.pt" > "$M/$name/eval_${n}_delay$d.log" 2>&1 && [ -f "$out" ]; then
        "${PYTHON:-python3}" tools/mid_eval_log.py "$out" > "$M/$name/wandb_${n}_delay$d.log" 2>&1 || echo "  W&B upload failed (result file is kept): $M/$name/wandb_${n}_delay$d.log"
      else
        echo $(( $(tries "$fail") + 1 )) > "$fail"; echo "  failed: $M/$name/eval_${n}_delay$d.log"
      fi
    done
  done
  [ -n "${ONCE:-}" ] && break
  sleep "${SLEEP:-120}"
done
echo "$(date '+%F %T') mid_eval stopped"
