#!/usr/bin/env bash
# =====================================================================
#  STEP 3b (V2, fallback) - official DIOR on the DGX (login node)
#    cd ~/BTPYOLOAITODV2 && bash setup/06_download_dior_official.sh
#  Only needed if the STAR-IOD DIOR-IOD files (Baidu) cannot be used.
#  Source: Zenodo record 11213149 ("DIOR dataset", DIOR-VOC.zip, 7.4 GB,
#  md5 fc722ffcfc4579fcb7acc111cb79b08d), a public mirror of the original
#  release (the original page no longer answers). Resumable (wget -c);
#  extraction at low priority into $DIOR_ROOT. Then set DIOR_SOURCE=official
#  in config.env and run the split check (run/check_dior_split.sh).
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR" "$DIOR_ROOT"
LOG="$LOG_DIR/download_dior_official_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'echo; echo "!!!!! DIOR DOWNLOAD FAILED at line $LINENO (see $LOG). Re-run to resume."; exit 1' ERR
URL="https://zenodo.org/records/11213149/files/DIOR-VOC.zip?download=1"
MD5="fc722ffcfc4579fcb7acc111cb79b08d"
ZIP="$DIOR_ROOT/DIOR-VOC.zip"
if [ ! -f "$ZIP.md5_ok" ]; then
    echo "== downloading $URL -> $ZIP (7.4 GB, resumable)"
    nice -n 19 wget -c --tries=30 --waitretry=15 --retry-connrefused \
        --read-timeout=120 --progress=dot:giga -O "$ZIP" "$URL"
    echo "== md5 check"
    GOT=$(nice -n 19 md5sum "$ZIP" | cut -d' ' -f1)
    if [ "$GOT" != "$MD5" ]; then
        echo "md5 mismatch: got $GOT, expected $MD5 -> the file is incomplete or"
        echo "different. Moving it aside; run the script again."
        mv "$ZIP" "$ZIP.BAD_$(date +%s)"; exit 1
    fi
    touch "$ZIP.md5_ok"
fi
echo "md5 OK: $ZIP"
if [ ! -f "$DIOR_ROOT/.extracted" ]; then
    echo "== extracting (low priority) into $DIOR_ROOT"
    nice -n 19 ionice -c3 unzip -q -n "$ZIP" -d "$DIOR_ROOT"
    touch "$DIOR_ROOT/.extracted"
fi
echo "== contents"
find "$DIOR_ROOT" -maxdepth 3 -type d | head -30
echo "xml files: $(find "$DIOR_ROOT" -name '*.xml' | wc -l)  (official DIOR: 23463)"
echo "jpg files: $(find "$DIOR_ROOT" -iname '*.jpg' | wc -l)  (official DIOR: 23463)"
echo "split lists: $(find "$DIOR_ROOT" -name 'train.txt' -o -name 'val.txt' -o -name 'test.txt' | tr '\n' ' ')"
echo
echo " DONE. Next: set  export DIOR_SOURCE=official  in config.env, then"
echo "       bash run/check_dior_split.sh official"
