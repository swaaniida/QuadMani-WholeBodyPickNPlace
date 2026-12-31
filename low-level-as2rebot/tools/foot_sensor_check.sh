#!/usr/bin/env bash
# Is foot contact reported on rough ground? Compares triangle mesh and heightfield, and net contact force and foot sensors.
# Only reads the policy and prints results. Safe while training runs (uses about 2-4 GB of GPU memory). Usage: tools/foot_sensor_check.sh [cpu]
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
t=$(mktemp ./.run_tool.XXXX); trap 'rm -f "$t"' EXIT
sed 's/-m as2rebot.run "\$@"/-m tools.foot_sensor_check "$@"/' run.sh > "$t"
for mesh in ${MESHES:-flat trimesh heightfield}; do bash "$t" --device "${1:-cuda:0}" --num-envs "${NUM_ENVS:-512}" --mesh $mesh ${EXTRA:-} 2>&1 | grep -aE 'RESULT|Error' ; done
