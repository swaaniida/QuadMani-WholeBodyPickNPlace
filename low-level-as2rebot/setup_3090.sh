#!/usr/bin/env bash
# Usage: ./setup_3090.sh /path/to/isaacgym/python     (Linux + NVIDIA driver >= 470 + conda)
# Creates the conda environment "as2rebot"; changes nothing outside it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
GYM="${1:?give the isaacgym/python folder}"; GYM="$(readlink -f "$GYM")"
[ "$(uname -s)" = Linux ] || { echo "Isaac Gym needs Linux"; exit 1; }
[ -d "$GYM/isaacgym" ] || { echo "Not an Isaac Gym python folder: $GYM"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
command -v conda >/dev/null || { echo "Install Miniconda first"; exit 1; }
eval "$(conda shell.bash hook)"
conda env list | grep -qE '^as2rebot ' || conda create -y -n as2rebot python=3.8
conda activate as2rebot
pip install "setuptools==59.5.0" torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
command -v g++ >/dev/null || { echo "Install a C++ compiler: sudo apt install build-essential"; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU', torch.cuda.get_device_name(0))"
printf 'export ISAACGYM_PYTHON=%q\n' "$GYM" > env.local
echo "Ready. Next: conda activate as2rebot && ./gpu_check.sh"
