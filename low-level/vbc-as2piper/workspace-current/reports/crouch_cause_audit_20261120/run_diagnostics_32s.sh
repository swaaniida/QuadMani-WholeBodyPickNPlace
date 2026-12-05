#!/usr/bin/env bash
set -euo pipefail
umask 0002
ROOT=/data/team/users/suhwan/vbc-as2piper
OUT="$ROOT/reports/crouch_cause_audit_20261120"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$ROOT/low-level-as2piper-head-orin/.torch_extensions"
export MAX_JOBS=2
BASE="$ROOT/github-export/low-level/vbc-as2piper/low-level-as2piper-head-orin-nocontact"
export PYTHONPATH="$BASE:$BASE/rsl_rl_local:$ROOT/low-level-as2piper-head-orin-nocontact/.deps:$ROOT/low-level-as2piper-head-orin-deploy/.wandb_deps:$ROOT/third_party/isaacgym/python"
python "$OUT/capture_diagnostics_32s.py" --run "$ROOT/low-level-as2piper-head-orin-nocontact/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_200N_0.18m" --output "$OUT/previous200N_32s" > "$OUT/previous200N_32s.log" 2>&1
BASE="$ROOT/low-level-as2piper-head-orin-deploy"
export PYTHONPATH="$BASE:$BASE/rsl_rl_local:$BASE/.deps:$BASE/.wandb_deps:$ROOT/third_party/isaacgym/python"
python "$OUT/capture_diagnostics_32s.py" --run "$BASE/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_70N_20261115T133137Z" --output "$OUT/current70N_32s" > "$OUT/current70N_32s.log" 2>&1
