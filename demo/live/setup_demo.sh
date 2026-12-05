#!/usr/bin/env bash
# BTP live demo: one-time setup (Ubuntu, either WSL on Windows or native Linux).
#
#     bash demo/live/setup_demo.sh            (run from the repository root)
#
# What it does (safe to re-run; finished parts are kept):
#   1. copies the YOLO-IOD code (code/YOLO-IOD) and the demo files to ~/btp_live
#   2. builds a Python 3.10 venv with the project's pinned stack
#      (torch 2.0.1, mmcv 2.0.0, mmdet 3.0.0); CPU build if no NVIDIA GPU is visible
#   3. downloads the 23 trained checkpoints (~6.9 GB) from Hugging Face into
#      ~/btp_live/live_pack (repo id in demo/live/MODELS_REPO), or unpacks
#      BTP_live_pack*.tar if you have them in demo/
#   4. checks the environment
# Then start the demo with:  bash ~/btp_live/start_demo.sh   and open http://localhost:8765
#
# Options (environment variables):
#   BTP_LIVE_DIR   install folder (default ~/btp_live)
#   BTP_FORCE_CPU=1  build the CPU version of PyTorch even if a GPU is visible
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
L="${BTP_LIVE_DIR:-$HOME/btp_live}"
VENV="$L/venv"
mkdir -p "$L"
LOGF="$L/setup_log.txt"
exec > >(tee -a "$LOGF") 2>&1
trap 'echo; echo "!!! SETUP FAILED at line $LINENO. Re-run the same command; the log is in $LOGF"' ERR
echo; echo "######## BTP live demo setup  $(date)  kernel $(uname -r)  cpus $(nproc)"
[ -d "$REPO/code/YOLO-IOD" ] || { echo "Cannot find code/YOLO-IOD next to demo/. Run this script from inside the cloned repository."; exit 1; }
df -h "$HOME" | tail -1 | awk '{print "   free space in home: "$4" (need about 12 GB)"}'

echo "== [1/5] code + demo files -> $L"
mkdir -p "$L/YOLO-IOD"
cp -r "$REPO/code/YOLO-IOD/." "$L/YOLO-IOD/"
find "$L/YOLO-IOD" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
cp "$HERE/demo_server.py" "$HERE/live.html" "$HERE/gt.html" "$HERE/start_demo.sh" "$HERE/download_models.py" "$HERE/MODELS_REPO" "$L/"
mkdir -p "$L/gt" && cp "$HERE/gt/"*.json "$L/gt/"
cp "$REPO/code/setup/constraints.txt" "$L/constraints.txt"

echo "== [2/5] system libraries for OpenCV (sudo password may be asked)"
if command -v dpkg >/dev/null 2>&1 && ! dpkg -s libgl1 >/dev/null 2>&1; then
  sudo apt-get update && { sudo apt-get install -y libgl1 libglib2.0-0t64 || sudo apt-get install -y libgl1 libglib2.0-0; }
fi
HAS_GPU=0
if [ "${BTP_FORCE_CPU:-0}" != 1 ] && { command -v nvidia-smi >/dev/null 2>&1 || [ -x /usr/lib/wsl/lib/nvidia-smi ]; }; then
  HAS_GPU=1
  SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
  echo "   NVIDIA GPU: $($SMI --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1) -> CUDA 11.8 build of PyTorch"
else
  echo "   no NVIDIA GPU (or BTP_FORCE_CPU=1) -> CPU build of PyTorch; the demo runs on the CPU (5-20 s per image)"
fi

if [ -f "$VENV/.btp_live_ok" ]; then
  echo "== [3/5] environment already complete ($VENV)"
else
  echo "== [3/5] Python 3.10 (via uv) and packages"
  export PATH="$HOME/.local/bin:$PATH"
  if ! { command -v uv >/dev/null 2>&1 && uv --version 2>/dev/null | grep -q '^uv '; }; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    hash -r
  fi
  echo "   uv: $(uv --version)"
  uv python install 3.10
  PY310=$(uv python find 3.10)
  echo "   python: $PY310"
  rm -rf "$VENV"
  "$PY310" -I -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  # no pip cache: the 2.3 GB CUDA wheel going through the cache crashed WSL on one laptop
  export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_PROGRESS_BAR=off
  if [ $HAS_GPU = 1 ]; then TV=cu118; else TV=cpu; fi
  export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/$TV
  C="$L/constraints_$TV.txt"
  sed -e "s/+cu118/+$TV/" "$L/constraints.txt" > "$C"
  python -m pip install --upgrade "pip==24.0" "setuptools==69.5.1" "wheel==0.43.0"
  pip install -c "$C" "torch==2.0.1+$TV" "torchvision==0.15.2+$TV"
  pip install -c "$C" "numpy==1.26.4" "mmengine==0.10.3"
  pip install -c "$C" --only-binary=mmcv "mmcv==2.0.0" -f "https://download.openmmlab.com/mmcv/dist/$TV/torch2.0/index.html"
  pip install -c "$C" "mmdet==3.0.0"
  pip install -c "$C" "transformers==4.36.2" "tokenizers==0.15.2" "huggingface-hub==0.23.5" "safetensors==0.4.5" \
      "timm==0.6.13" "albumentations==1.3.1" "qudida==0.0.4" "scikit-image==0.22.0" "scikit-learn==1.3.2" \
      "scipy==1.11.4" "opencv-python==4.9.0.80" "opencv-python-headless==4.9.0.80" "pycocotools==2.0.7" \
      "yapf==0.40.1" prettytable terminaltables tqdm
  pip install --no-deps -e "$L/YOLO-IOD/third_party/mmyolo"
  pip install --no-deps -e "$L/YOLO-IOD"
  touch "$VENV/.btp_live_ok"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "== [4/5] models -> $L/live_pack"
NPTH=$(ls "$L/live_pack/"*.pth 2>/dev/null | wc -l)
if [ "$NPTH" -ge 23 ] && [ -d "$L/live_pack/clip-vit-base-patch32" ]; then
  echo "   already there ($NPTH models)"
elif ls "$REPO/demo/"BTP_live_pack*.tar >/dev/null 2>&1; then
  for t in "$REPO/demo/"BTP_live_pack*.tar; do echo "   unpacking $(basename "$t")"; tar xf "$t" -C "$L"; done
else
  python "$L/download_models.py" --dest "$L/live_pack"
fi
echo "   $(ls "$L/live_pack/"*.pth | wc -l) models"

echo "== [5/5] check"
python - <<'P'
import torch, mmcv, mmdet, mmengine
from mmcv.ops import batched_nms  # noqa: F401  (fails if mmcv has no compiled ops)
print(f"   torch {torch.__version__}, mmcv {mmcv.__version__}, mmdet {mmdet.__version__}, "
      f"CUDA available: {torch.cuda.is_available()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
P
echo
echo "READY. Start the demo with:   bash $L/start_demo.sh      then open http://localhost:8765"
echo "(Windows: double-click demo\\live\\Start_Live_Demo.bat)"
echo "Optional, for the ground-truth page /gt: put AI-TOD val.zip in $L/data/AITOD/ and the DIOR"
echo "images in $L/data/DIOR/JPEGImages/ (see annotations/README.md for the download links)."
