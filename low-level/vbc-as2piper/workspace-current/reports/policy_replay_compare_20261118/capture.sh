#!/usr/bin/env bash
set -euo pipefail
umask 0002
ROOT=/data/team/users/suhwan/vbc-as2piper
BASE="$ROOT/low-level-as2piper-head-orin-deploy"
OUT="$ROOT/reports/policy_replay_compare_20261118"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$BASE/.wandb_deps:$BASE:$BASE/.deps:$BASE/rsl_rl_local:$ROOT/third_party/isaacgym/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$ROOT/low-level-as2piper-head-orin/.torch_extensions"
export MAX_JOBS=2
RUN="$BASE/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_70N_20261115T133137Z"
python "$OUT/capture_ground.py" --run "$RUN" --output "$OUT/current_ground64" > "$OUT/capture_ground.log" 2>&1
python "$OUT/capture_motion.py" --run "$RUN" --output "$OUT/current_motion36" > "$OUT/capture_motion.log" 2>&1
