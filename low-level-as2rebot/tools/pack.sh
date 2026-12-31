#!/usr/bin/env bash
# Make as2rebot_train.tar.gz (code, URDF, collision meshes, start checkpoint, design document). Isaac Gym is not included.
# Usage: tools/pack.sh [output file]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; OUT="$(readlink -m "${1:-$HERE/as2rebot_train.tar.gz}")"
STAGE="$(mktemp -d)"
cd "$HERE/.."
tar --exclude='runs' --exclude='.torch_extensions' --exclude='__pycache__' --exclude='*.tar.gz' --exclude='*.local' -cf - low-level-as2rebot | tar -xf - -C "$STAGE"
cp docs/rebot_low_level_design/DESIGN_KO.md "$STAGE/low-level-as2rebot/DESIGN_KO.md"
sed -i 's#(../docs/rebot_low_level_design/DESIGN_KO.md)#(DESIGN_KO.md)#' "$STAGE/low-level-as2rebot/README_KO.md"
tar --owner=0 --group=0 -czf "$OUT" -C "$STAGE" low-level-as2rebot
rm -r "$STAGE"; ls -l "$OUT"
