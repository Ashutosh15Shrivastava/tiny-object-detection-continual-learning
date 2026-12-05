#!/usr/bin/env bash
# =====================================================================
#  STEP 3a (V2) - place the STAR-IOD release (DIOR-IOD / DOTA-IOD from
#  Baidu Netdisk) on the DGX (login node)
#    1. on the PC, copy the archives UNCHANGED to the DGX, one file per
#       scp command (see docs/DGX_RUN_GUIDE.md section 3.1), into
#         $BTP_DATA_DIR/STAR_IOD_downloads/DIOR/   and   .../DOTA/
#    2. cd ~/BTPYOLOAITODV2 && bash setup/07_place_dior_dota_iod.sh DIOR
#       (and later  ... DOTA  if DOTA-IOD was downloaded)
#  Extracts every archive of that folder (zip, tar, tar.gz, 7z; multi-part
#  .zip/.z01 or .7z.001 sets too) at low priority into $DIOR_IOD_ROOT
#  (or $DOTA_IOD_ROOT) and lists what it found. Archives are never deleted.
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
WHICH="${1:?usage: bash setup/07_place_dior_dota_iod.sh DIOR|DOTA}"
SRC="${STAR_IOD_DOWNLOADS:-$BTP_DATA_DIR/STAR_IOD_downloads}/$WHICH"
case "$WHICH" in
    DIOR) DST="$DIOR_IOD_ROOT" ;;
    DOTA) DST="$DOTA_IOD_ROOT" ;;
    *) echo "first argument: DIOR or DOTA"; exit 1 ;;
esac
mkdir -p "$LOG_DIR" "$DST"
LOG="$LOG_DIR/place_${WHICH}_iod_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
[ -d "$SRC" ] || { echo "folder $SRC missing: copy the archives there first (scp)"; exit 1; }
echo "== archives in $SRC"
ls -la "$SRC"
echo "== md5 (compare with the PC: certutil -hashfile <file> MD5)"
( cd "$SRC" && md5sum * )
shopt -s nullglob
for f in "$SRC"/*; do
    b=$(basename "$f")
    case "$b" in
        *.z[0-9][0-9]|*.7z.[0-9][0-9][1-9]|*.7z.0[1-9][0-9]|*.part[2-9]*.rar) continue ;;
    esac
    echo "== extracting $b -> $DST"
    case "$b" in
        *.zip)            nice -n 19 unzip -q -n "$f" -d "$DST" ;;
        *.tar)            nice -n 19 tar -xf "$f" -C "$DST" ;;
        *.tar.gz|*.tgz)   nice -n 19 tar -xzf "$f" -C "$DST" ;;
        *.7z|*.7z.001)    command -v 7z >/dev/null || { echo "7z is not installed on the DGX: extract on the PC (7-Zip) and copy the folder instead"; exit 1; }
                          nice -n 19 7z x -aos -o"$DST" "$f" ;;
        *.rar)            echo "$b: rar is not supported here: extract it on the PC (7-Zip) and copy the extracted folder"; exit 1 ;;
        *)                echo "$b: not an archive, copied as is"; cp -n "$f" "$DST/" ;;
    esac
done
echo "== what is in $DST now"
find "$DST" -maxdepth 3 -type d | head -30
echo "json files:"; find "$DST" -name '*.json' -printf '  %p  (%s bytes)\n' | head -30
echo "images: $(find "$DST" -iname '*.jpg' -o -iname '*.png' -o -iname '*.tif' | wc -l)"
echo
echo " DONE. Next (DIOR): bash run/check_dior_split.sh stariod"
echo " If the check cannot identify the train/test json, send this log."
