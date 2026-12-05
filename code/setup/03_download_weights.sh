#!/usr/bin/env bash
# =====================================================================
#  STEP 3 - pre-trained weights into $PROJECT_ROOT/weights
#    cd ~/BTPYOLOAITODV2 && bash setup/03_download_weights.sh
#  * YOLO-World v2 X stage-1 checkpoint x_stage1-62b674ad.pth (the name
#    contains the start of its SHA-256 -> verified)
#  * CLIP text model openai/clip-vit-base-patch32 (stored locally, so the
#    training never needs internet)
#  First choice: COPY them from the v1 project ($V1_PROJECT_ROOT/weights,
#  read-only, only read). If that is not possible, download with wget
#  (resumable). Safe to re-run.
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR" "$WEIGHTS_DIR"
LOG="$LOG_DIR/download_weights_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'echo; echo "!!!!! WEIGHT SETUP FAILED at line $LINENO (see $LOG). Re-run to resume."; exit 1' ERR
[ -f "$VENV_DIR/.btp_env_complete" ] || { echo "Run setup/01_create_env.sh first"; exit 1; }
WGET="wget -c --tries=30 --waitretry=15 --retry-connrefused --read-timeout=120 --progress=dot:giga"
V1W="$V1_PROJECT_ROOT/weights"

CK="$WEIGHTS_DIR/x_stage1-62b674ad.pth"
if [ ! -f "$CK.sha_ok" ]; then
    if [ -f "$V1W/x_stage1-62b674ad.pth.sha_ok" ]; then
        echo "== copying YOLO-World checkpoint from $V1W (read-only source)"
        nice -n 19 cp "$V1W/x_stage1-62b674ad.pth" "$CK.tmp"
        mv "$CK.tmp" "$CK"
    else
        echo "== downloading YOLO-World checkpoint"
        $WGET -O "$CK" https://huggingface.co/wondervictor/YOLO-World-V2.1/resolve/main/x_stage1-62b674ad.pth
    fi
    H=$(sha256sum "$CK" | cut -c1-8)
    if [ "$H" != "62b674ad" ]; then
        mv "$CK" "$CK.BAD"; echo "checksum mismatch ($H) - run again"; exit 1
    fi
    touch "$CK.sha_ok"
fi
echo "YOLO-World checkpoint OK: $CK"

CLIP="$WEIGHTS_DIR/clip-vit-base-patch32"
mkdir -p "$CLIP"
echo "== CLIP text model files"
for f in config.json merges.txt preprocessor_config.json special_tokens_map.json \
         tokenizer.json tokenizer_config.json vocab.json pytorch_model.bin; do
    if [ -f "$CLIP/$f.ok" ]; then echo "  have $f"; continue; fi
    if [ -f "$V1W/clip-vit-base-patch32/$f.ok" ]; then
        echo "  copying $f from v1"
        nice -n 19 cp "$V1W/clip-vit-base-patch32/$f" "$CLIP/$f.tmp"
        mv "$CLIP/$f.tmp" "$CLIP/$f"
    else
        $WGET -O "$CLIP/$f" "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/$f"
    fi
    touch "$CLIP/$f.ok"
done

echo "== checking that CLIP loads offline"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
python - "$CLIP" <<'PYEOF'
import sys
from transformers import AutoTokenizer, CLIPTextModelWithProjection
d = sys.argv[1]
tok = AutoTokenizer.from_pretrained(d)
m = CLIPTextModelWithProjection.from_pretrained(d)
out = m(**tok(text=['vehicle'], return_tensors='pt')).text_embeds
assert tuple(out.shape) == (1, 512), out.shape
print('CLIP OK:', d)
PYEOF
echo
echo "==================================================================="
echo " WEIGHTS READY in $WEIGHTS_DIR"
echo " next: bash run/check_ready.sh"
echo "==================================================================="
