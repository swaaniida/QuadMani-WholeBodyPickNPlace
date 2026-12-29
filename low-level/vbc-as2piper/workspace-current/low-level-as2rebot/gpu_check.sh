#!/usr/bin/env bash
# Self-tests, then 50 training iterations on the rough map (the largest memory use) with 6144 environments, then 4096 if that fails. Writes num_envs.local for train_compare.sh.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p runs
for n in 6144 4096; do
  name="gpucheck_${n}_$(date +%Y%m%d_%H%M%S)"; mkdir -p runs
  echo "Testing $n environments ..."
  ok=1
  for preset in B0 R; do      # flat ground, then the full rough map, with the real number of robots
    log="runs/gpucheck_selftest_${preset}_$n.log"; ./run.sh --mode check --preset $preset --num-envs "$n" > "$log" 2>&1
    grep -aE '^stand|SELF-TEST|Physics Device|GPU Pipeline|Robots without' "$log" | sed "s/^/[$preset] /"
    for want in 'Physics Device: cuda' 'GPU Pipeline: enabled'; do grep -aq "$want" "$log" || { echo "Missing '$want': physics is not running on the GPU (see $log)"; exit 1; }; done
    if grep -aq 'Robots without ground contact' "$log"; then
      [ $preset = B0 ] && { echo "Foot contact is missing on flat ground: do not train (see $log)"; exit 1; }
      echo "WARNING: foot contact is missing on rough ground. Flat comparison runs are fine; use '--preset R --terrain flat' for stage R (see README_KO.md)."
      CHECK_PRESET=B0; continue
    fi
    grep -aq 'SELF-TEST OK' "$log" || { echo "Self-test $preset failed:"; tail -5 "$log"; ok=0; break; }
  done
  [ $ok = 1 ] || continue
  ./run.sh --mode train --preset "${CHECK_PRESET:-R}" --wandb disabled --num-envs "$n" --iterations 50 --name "$name" > "runs/$name.log" 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2>/dev/null; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES:-0}" | head -1); [ "${used:-0}" -gt "$peak" ] && peak=$used; sleep 2
  done
  if wait $pid; then
    echo "$n" > num_envs.local
    "${PYTHON:-python3}" - "runs/$name/metrics.jsonl" "$n" "$peak" <<'P'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1])][10:]; sec = sum(r['Perf/seconds'] for r in rows) / len(rows)
print('OK %s environments: %.2f s/iteration, peak GPU memory %s MiB' % (sys.argv[2], sec, sys.argv[3]))
print('Estimated time: one comparison run (5000) %.1f h, all nine %.1f h, stage R (20000) %.1f h' % (sec * 5000 / 3600, sec * 45000 / 3600, sec * 20000 / 3600))
P
    exit 0
  fi
  echo "$n environments failed; last lines of runs/$name.log:"; tail -5 "runs/$name.log"
done
exit 1
