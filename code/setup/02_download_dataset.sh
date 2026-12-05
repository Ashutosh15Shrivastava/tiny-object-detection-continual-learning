#!/usr/bin/env bash
# =====================================================================
#  STEP 2 - download the full AI-TOD dataset into $DATASET_ROOT
#           (= /home/ashutosh/AITOD_dataset, a folder NEXT TO the project)
#
#    cd ~/BTPYOLOAITODV2 && bash setup/02_download_dataset.sh
#
#  NOT NEEDED if /home/ashutosh/AITOD_dataset already exists (it does: it
#  was downloaded for v1 and is shared read-only). Kept for completeness.
#
#  ~25 GB download, ~75 GB on disk in total (zips are kept for reuse).
#  Uses plain wget (resumable) - the Python Hugging Face downloader was
#  killed on the DGX. Run inside "screen"/"tmux" so a closed terminal does
#  not stop it. Safe to re-run: finished files / checks / extractions are
#  skipped and interrupted downloads continue where they stopped.
#  Verifies SHA-256 (train/test) or CRC (others) and that every annotated
#  image exists.
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/download_dataset_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'echo; echo "!!!!! DATASET DOWNLOAD FAILED at line $LINENO (see $LOG). Re-run the same command to resume."; exit 1' ERR
for t in wget unzip sha256sum python3; do
    command -v "$t" >/dev/null || { echo "'$t' is not installed on this machine"; exit 1; }
done

BASE_URL=https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/main
DL="$DATASET_ROOT/downloads"
mkdir -p "$DL"
FILES="annotations_v1.zip annotations_v2.zip val.zip
       train.zip.part1 train.zip.part2 train.zip.part3 train.zip.part4
       test.zip.part1 test.zip.part2 test.zip.part3 test.zip.part4"
SHA_train=c399cc32c39eba5fd0dacdcde1ec12408f862a52c20aa295b87faeb01fd9bb4d
SHA_test=f33fec10e24b07d13273299a434ffef30ca3ad20e39c2931466dc415b9d529ec

echo "== AI-TOD -> $DATASET_ROOT   ($(date))"
echo "== [1/4] download with wget (resumable)"
for f in $FILES; do
    if [ -f "$DL/$f.ok" ]; then echo "  have $f"; continue; fi
    echo "  downloading $f ..."
    wget -c --tries=30 --waitretry=15 --retry-connrefused --read-timeout=120 \
         --progress=dot:giga -O "$DL/$f" "$BASE_URL/$f"
    touch "$DL/$f.ok"
done

echo "== [2/4] join split archives + SHA-256"
join_parts() {   # $1 = train | test
    local name="$1" out="$DL/$1.zip" want
    want="SHA_$1"; want="${!want}"
    if [ -f "$out.sha_ok" ]; then echo "  $name.zip already joined and verified"; return; fi
    echo "  joining $name.zip.part1-4 -> $name.zip"
    cat "$DL/$name.zip.part1" "$DL/$name.zip.part2" "$DL/$name.zip.part3" \
        "$DL/$name.zip.part4" > "$out.tmp"
    mv "$out.tmp" "$out"
    echo "  checking SHA-256 of $name.zip (takes a few minutes) ..."
    local got; got=$(sha256sum "$out" | cut -d' ' -f1)
    if [ "$got" != "$want" ]; then
        mv "$out" "$out.BAD"
        rm -f "$DL/$name.zip.part"?.ok
        echo "  SHA-256 MISMATCH for $name.zip -> parts marked for re-download; run this script again"
        exit 1
    fi
    touch "$out.sha_ok"; echo "  $name.zip: SHA-256 OK"
}
join_parts train
join_parts test

echo "== [3/4] integrity test + extraction"
crc_test() {
    if [ -f "$1.crc_ok" ]; then return; fi
    echo "  CRC test of $(basename "$1") ..."
    unzip -tq "$1" > /dev/null || { echo "  $1 is corrupt: delete $1 and $1.ok, then re-run"; exit 1; }
    touch "$1.crc_ok"
}
extract() {      # $1 = zip, $2 = split name or "" (annotations)
    local zip="$1" split="$2" marker target tops
    marker="$DATASET_ROOT/.extracted_$(basename "$zip")"
    if [ -f "$marker" ]; then echo "  $(basename "$zip") already extracted"; return; fi
    target="$DATASET_ROOT"
    if [ -n "$split" ]; then
        tops=$(unzip -Z1 "$zip" | cut -d/ -f1 | grep -v '^$' | sort -u | tr '\n' ' ')
        [ "$tops" = "$split " ] || target="$DATASET_ROOT/$split"
    fi
    echo "  extracting $(basename "$zip") -> $target (gently, in short chunks)"
    mkdir -p "$target"
    local n start=0 chunk=1000
    n=$(python3 "$PROJECT_ROOT/setup/extract_chunk.py" "$zip" "$target" --count-only)
    while [ "$start" -lt "$n" ]; do
        nice -n 19 ionice -c3 python3 "$PROJECT_ROOT/setup/extract_chunk.py" \
            "$zip" "$target" --start "$start" --count "$chunk" --mb-per-s 40
        start=$((start + chunk))
        sleep 2
    done
    touch "$marker"
}
crc_test "$DL/annotations_v1.zip"; extract "$DL/annotations_v1.zip" ""
crc_test "$DL/annotations_v2.zip"; extract "$DL/annotations_v2.zip" ""
crc_test "$DL/val.zip";            extract "$DL/val.zip" val
extract "$DL/train.zip" train      # already verified by SHA-256
extract "$DL/test.zip" test

echo "== [4/4] verify that every annotated image exists"
[ -f "$VENV_DIR/.btp_env_complete" ] || { echo "Run setup/01_create_env.sh first"; exit 1; }
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python "$PROJECT_ROOT/setup/download_aitod.py" --root "$DATASET_ROOT" --verify-only
echo
echo "==================================================================="
echo " DATASET READY in $DATASET_ROOT"
echo " next: bash setup/03_download_weights.sh"
echo "==================================================================="
