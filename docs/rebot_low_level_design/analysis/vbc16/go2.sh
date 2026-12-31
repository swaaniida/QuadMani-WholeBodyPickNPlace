#!/usr/bin/env bash
# go.sh <b1|rebot|piper> args...
S="$(cd "$(dirname "$0")/.." && pwd)"; umask 0002
D=$S/cur; RSL=$D/rsl_rl_local
IG=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MAX_JOBS=1 TORCH_EXTENSIONS_DIR=$S/torch_ext PYTHONPATH=$D:$RSL:$IG
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so'; then for d in /usr/local/cuda*/compat; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}" && break; done; fi
cd $D && exec python3 $S/bin/vt2.py --out $S/hw2/out "$@"
