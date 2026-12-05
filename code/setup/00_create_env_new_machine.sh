#!/usr/bin/env bash
# =====================================================================
#  STEP 0 (GitHub copy, new machine only) - CREATE the Python environment
#    cd code && bash setup/00_create_env_new_machine.sh
#  then bash setup/01_create_env.sh checks it. This is the creation script of
#  the earlier BTPYOLOAITOD project folder; the final runs reused the venv it
#  built (VENV_DIR in config.env). Not part of the code fingerprint.
#
#
#  Same pinned stack as v1 (BTP8NOVENV, which is never touched) plus gdown
#  (only used to download the AI-TOD-v2 test labels).
#
#  * uses the server's Python 3.10 ($PYTHON310 in config.env)
#  * installs exactly pinned versions (setup/constraints.txt)
#  * mmcv is installed ONLY from OpenMMLab's pre-built CUDA 11.8 / torch 2.0
#    wheel (compiling mmcv 2.0.0 with the server's gcc 13 / CUDA 12.2 fails)
#  * ends with "python -m aitod.checks --env-only"
#  Needs internet (login node has it). No GPU needed. ~10-20 minutes.
#  Re-running is safe: an already complete env is kept, an incomplete one
#  (e.g. killed on the login node) is CONTINUED. --force rebuilds from
#  scratch (the old env is moved aside, not deleted).
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/setup_env_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'echo; echo "!!!!! ENVIRONMENT SETUP FAILED at line $LINENO (see $LOG). Send this log for help."; exit 1' ERR

echo "== Creating environment $VENV_DIR  ($(date))"
if [ ! -x "$PYTHON310" ]; then
    echo "Python 3.10 not found at $PYTHON310 (edit PYTHON310 in config.env)"; exit 1
fi
"$PYTHON310" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version' \
    || { echo "$PYTHON310 is not Python 3.10"; exit 1; }

if [ -f "$VENV_DIR/.btp_env_complete" ] && [ "${1:-}" != "--force" ]; then
    echo "Environment already complete ($VENV_DIR/.btp_env_complete exists)."
    echo "Nothing to do. Use:  bash setup/01_create_env.sh --force  to rebuild."
    exit 0
fi
if [ -d "$VENV_DIR" ] && [ "${1:-}" = "--force" ]; then
    if [ -f "$VENV_DIR/pyvenv.cfg" ] && [ "$(basename "$VENV_DIR")" = "BTPYOLOAITOD" ]; then
        # never delete: the old env is moved aside (remove it yourself later
        # if you want the disk space back)
        OLD_ENV="${VENV_DIR}._old_$(date +%Y%m%d_%H%M%S)"
        echo "Moving old environment $VENV_DIR -> $OLD_ENV"
        mv "$VENV_DIR" "$OLD_ENV"
    else
        echo "$VENV_DIR exists but is not a BTPYOLOAITOD venv - refusing to touch it."; exit 1
    fi
fi
# An INCOMPLETE environment (e.g. the install was killed on the login node)
# is simply continued: pip skips everything that is already installed.
if [ -f "$VENV_DIR/pyvenv.cfg" ]; then
    echo "Continuing the incomplete environment $VENV_DIR"
else
    mkdir -p "$(dirname "$VENV_DIR")"
    "$PYTHON310" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

export PIP_DISABLE_PIP_VERSION_CHECK=1
# Light on the login node: no byte-compiling of the installed files (the
# slowest part of installing PyTorch; Python compiles on first use instead)
# and the lowest CPU / disk priority. If a step is still killed, just run
# the script again: finished packages are skipped.

renice -n 19 $$ >/dev/null 2>&1 || true
ionice -c3 -p $$ >/dev/null 2>&1 || true
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu118
C="$PROJECT_ROOT/setup/constraints.txt"
MMCV_LINKS=https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

echo "== [1/7] pip / setuptools"
python -m pip install --upgrade "pip==24.0" "setuptools==69.5.1" "wheel==0.43.0"
echo "== [2/7] PyTorch 2.0.1 (CUDA 11.8 build)"
pip install --no-compile -c "$C" "torch==2.0.1+cu118" "torchvision==0.15.2+cu118"
echo "== [3/7] numpy + mmengine"
pip install --no-compile -c "$C" "numpy==1.26.4" "mmengine==0.10.3"
echo "== [4/7] mmcv 2.0.0 (pre-built wheel only, never compiled)"
pip install --no-compile -c "$C" --only-binary=mmcv "mmcv==2.0.0" -f "$MMCV_LINKS"
echo "== [5/7] mmdet + other libraries"
pip install --no-compile -c "$C" "mmdet==3.0.0"
pip install --no-compile -c "$C" "transformers==4.36.2" "tokenizers==0.15.2" \
    "huggingface-hub==0.23.5" "safetensors==0.4.5" "timm==0.6.13" \
    "albumentations==1.3.1" "qudida==0.0.4" "scikit-image==0.22.0" \
    "scikit-learn==1.3.2" "scipy==1.11.4" "opencv-python==4.9.0.80" \
    "opencv-python-headless==4.9.0.80" "pycocotools==2.0.7" "yapf==0.40.1" \
    prettytable terminaltables tqdm
echo "== gdown (Google-Drive downloader, for the AI-TOD-v2 test labels)"
pip install --no-compile -c "$C" "gdown==5.2.0"
echo "== [6/7] project code (vendored mmyolo + yolo_world), editable, no deps"
pip install --no-compile --no-deps -e "$REPO_DIR/third_party/mmyolo"
pip install --no-compile --no-deps -e "$REPO_DIR"
echo "== pip check (informational)"
pip check || true
pip freeze > "$LOG_DIR/pip_freeze_BTPYOLOAITOD.txt"

echo "== [7/7] environment checks"
cd "$REPO_DIR"
python -m aitod.checks --env-only
touch "$VENV_DIR/.btp_env_complete"
echo
echo "==================================================================="
echo " ENVIRONMENT READY: $VENV_DIR"
echo " activate with:  source $VENV_DIR/bin/activate"
echo " next:           bash setup/02_download_dataset.sh"
echo "==================================================================="
