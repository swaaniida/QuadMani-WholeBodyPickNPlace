#!/usr/bin/env bash
set -euo pipefail
umask 0002
exec python3 "$(dirname "$0")/serve.py"
