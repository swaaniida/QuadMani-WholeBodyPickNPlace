#!/usr/bin/env bash
# While the comparison runs train: evaluate every 1000th checkpoint without exploration noise (nominal robot, flat, 0 kg).
# The checkpoint is copied to runs/mid/<run>/ first, so training folders are never written. Only one instance runs.
# Each policy is evaluated with the arm mode it was trained with (manifest.json is copied along with the checkpoint).
# Other runs: RUN_NAMES="cmp_*_seed? geo_*" ./tools/mid_eval.sh   (name patterns below runs/, separated by spaces)
# Extra options: EVAL_ARGS="--arm-ik vbc"; the result files and W&B runs then get the suffix _vbc.
# Usage: ./tools/mid_eval.sh          Stop: touch runs/mid/STOP          Results: runs/mid/<run>/eval_*.json and W&B runs mideval_*
set -uo pipefail
umask 0002
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R="${RUNS:-runs}"; M="$R/mid"; EVERY="${EVERY:-1000}"; mkdir -p "$M"
export WANDB_ENTITY="${WANDB_ENTITY:-quadruped_capstone}"
SHARED="$PWD/../low-level-as2piper-head-orin-deploy/.wandb_deps"; [ -d "$SHARED" ] && export PYTHONPATH="$SHARED${PYTHONPATH:+:$PYTHONPATH}"
exec 9>"$M/.lock"; flock -n 9 || { echo "mid_eval is already running"; exit 1; }
read -ra NAMES <<< "${RUN_NAMES:-cmp_*_seed?}"
# The same name as as2rebot/evaluate.py result_path gives.
terrain=flat; kg=0; push=""; arm=""; read -ra ARGS <<< "${EVAL_ARGS:-}"
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  key="${ARGS[i]%%=*}"; value="${ARGS[i]#*=}"; [ "$key" = "${ARGS[i]}" ] && value="${ARGS[i+1]:-}"
  case "$key" in
    --arm-ik) arm="_$value";; --push) push=_push;; --eval-terrain) terrain="$value";; --eval-payload) kg=$(printf '%g' "$value");;
    --delay) echo "Use DELAYS=\"0 1\" instead of --delay"; exit 1;;
  esac
done
files() { local p; for p in "${NAMES[@]}"; do ls -d "$R"/$p/model_*.pt 2>/dev/null; done | sort -u; }
tries() { cat "$1" 2>/dev/null || echo 0; }
while [ ! -e "$M/STOP" ]; do
  while IFS= read -r ck <&3; do
    [ -f "$ck" ] || continue
    name=$(basename "$(dirname "$ck")"); n=${ck##*model_}; n=${n%.pt}
    [ "$n" -gt 0 ] && [ $((n % EVERY)) -eq 0 ] || continue
    for d in ${DELAYS:-0 1}; do
      out="$M/$name/eval_model_${n}_${terrain}_${kg}kg_delay$d$push$arm.json"; tag="${n}_delay$d$push$arm"; fail="$M/$name/failed_$tag"
      [ -f "$out" ] && continue
      [ "$(tries "$fail")" -ge 2 ] && continue
      [ -e "$M/STOP" ] && break 3
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
      if [ -n "$free" ] && [ "$free" -lt 4000 ]; then echo "$(date '+%F %T') wait: only $free MiB of GPU memory free"; continue; fi
      mkdir -p "$M/$name"; [ -f "$M/$name/model_$n.pt" ] || cp "$ck" "$M/$name/model_$n.pt"
      [ -f "$(dirname "$ck")/manifest.json" ] && cp "$(dirname "$ck")/manifest.json" "$M/$name/manifest.json"
      echo "$(date '+%F %T') evaluate $name $n delay $d"
      if ./run.sh --mode evaluate --delay "$d" ${EVAL_ARGS:-} --checkpoint "$M/$name/model_$n.pt" > "$M/$name/eval_$tag.log" 2>&1 && [ -f "$out" ]; then
        "${PYTHON:-python3}" tools/mid_eval_log.py "$out" > "$M/$name/wandb_$tag.log" 2>&1 || echo "  W&B upload failed (result file is kept): $M/$name/wandb_$tag.log"
      else
        echo $(( $(tries "$fail") + 1 )) > "$fail"; echo "  failed: $M/$name/eval_$tag.log"
      fi
    done
  done 3< <(files)
  [ -n "${ONCE:-}" ] && break
  sleep "${SLEEP:-120}"
done
echo "$(date '+%F %T') mid_eval stopped"
