#!/usr/bin/env bash
set -euo pipefail
umask 0002
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${repo_dir}/.cache/warp}"
export PYTHONUNBUFFERED=1
cd "${repo_dir}"
exec "${repo_dir}/.venv/bin/python" scripts/as2_gui.py "$@"
