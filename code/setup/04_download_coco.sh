#!/usr/bin/env bash
# =====================================================================
#  STEP 4 (COCO experiments only) - MS COCO 2017 into $COCO_ROOT
#  (= /home/ashutosh/COCO_dataset, a NEW folder next to the project)
#
#    cd ~/BTPYOLOAITODV2 && bash setup/04_download_coco.sh
#
#  ~19 GB download (train2017 18 GB, val2017 1 GB, annotations 241 MB),
#  ~39 GB on disk (the zips are kept). Run it inside "screen" or "tmux".
#  It works like the AI-TOD download of v1, which worked on the DGX:
#    * plain wget -c (resumable), lowest CPU / disk priority (nice, ionice)
#    * unpacking in short, speed-limited chunks (a plain "unzip" of a big
#      archive was killed on the login node), already unpacked files are
#      skipped
#  If it stops or is killed: run the same command again; it continues.
#  At the end it checks that every image of the annotations exists.
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR" "$COCO_ROOT/downloads"
LOG="$LOG_DIR/download_coco_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'echo; echo "!!!!! COCO DOWNLOAD STOPPED at line $LINENO (see $LOG). Run the same command again to continue."; exit 1' ERR
for t in wget unzip md5sum python3; do
    command -v "$t" >/dev/null || { echo "'$t' is not installed"; exit 1; }
done
DL="$COCO_ROOT/downloads"
BASE=http://images.cocodataset.org
# file   url-path   md5 (published values; a mismatch falls back to a full
#                        zip integrity test before anything is rejected)
FILES="annotations_trainval2017.zip:annotations:f4bbac642086de4f52a3fdda2de5fa2c
val2017.zip:zips:442b8da7639aecaf257c1dceb8ba8c80
train2017.zip:zips:cced6f7f71b7629ddf16f17bbcfab6b2"

echo "== MS COCO 2017 -> $COCO_ROOT   ($(date))"
echo "== [1/3] download (resumable)"
for entry in $FILES; do
    f="${entry%%:*}"; rest="${entry#*:}"; sub="${rest%%:*}"; md5="${rest#*:}"
    if [ -f "$DL/$f.ok" ]; then echo "  have $f"; continue; fi
    echo "  downloading $f ..."
    nice -n 19 wget -c --tries=30 --waitretry=15 --retry-connrefused \
        --read-timeout=120 --progress=dot:giga -O "$DL/$f" "$BASE/$sub/$f"
    echo "  checking $f (md5) ..."
    got=$(nice -n 19 ionice -c3 md5sum "$DL/$f" | cut -d' ' -f1)
    if [ "$got" != "$md5" ]; then
        echo "  md5 of $f is $got (expected $md5) -> full zip test ..."
        if ! nice -n 19 ionice -c3 unzip -tq "$DL/$f" >/dev/null; then
            mv "$DL/$f" "$DL/$f.BAD"
            echo "  $f is damaged; it was renamed to $f.BAD. Run the script again"
            echo "  to download it again (delete the .BAD file yourself later)."
            exit 1
        fi
        echo "  zip test OK -> accepted"
    fi
    touch "$DL/$f.ok"
done

echo "== [2/3] unpacking gently (short chunks, max 40 MB/s)"
extract() {
    local zip="$1" marker n start=0 chunk=1000
    marker="$COCO_ROOT/.extracted_$(basename "$zip")"
    if [ -f "$marker" ]; then echo "  $(basename "$zip") already unpacked"; return; fi
    n=$(python3 "$PROJECT_ROOT/setup/extract_chunk.py" "$zip" "$COCO_ROOT" --count-only)
    echo "  $(basename "$zip"): $n entries -> $COCO_ROOT"
    while [ "$start" -lt "$n" ]; do
        nice -n 19 ionice -c3 python3 "$PROJECT_ROOT/setup/extract_chunk.py" \
            "$zip" "$COCO_ROOT" --start "$start" --count "$chunk" --mb-per-s 40
        start=$((start + chunk))
        sleep 1
    done
    touch "$marker"
}
extract "$DL/annotations_trainval2017.zip"
extract "$DL/val2017.zip"
extract "$DL/train2017.zip"

echo "== [3/3] every annotated image present"
nice -n 19 python3 - "$COCO_ROOT" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
for split in ('train2017', 'val2017'):
    ann = json.load(open(os.path.join(root, 'annotations', f'instances_{split}.json')))
    have = set(os.listdir(os.path.join(root, split)))
    miss = [im['file_name'] for im in ann['images'] if im['file_name'] not in have]
    print(f'  {split}: {len(ann["images"])} images in the annotations, '
          f'{len(miss)} missing, {len(ann["annotations"])} boxes, '
          f'{len(ann["categories"])} classes')
    if miss:
        sys.exit(f'missing images, e.g. {miss[:3]} -> run the script again')
PYEOF
echo
echo "==================================================================="
echo " COCO READY in $COCO_ROOT"
echo " next: sbatch run/quick_check.sbatch coco"
echo "==================================================================="
