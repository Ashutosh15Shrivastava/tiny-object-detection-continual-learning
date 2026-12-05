#!/usr/bin/env bash
# =====================================================================
#  STEP 5 (final AI-TOD trainval -> test runs only) - the official
#  AI-TOD-v2 label files, which include the v2 TEST labels that the
#  shared dataset folder does not have. Images are NOT downloaded: all
#  14,018 test images are already in /home/ashutosh/AITOD_dataset.
#
#    cd ~/BTPYOLOAITODV2 && bash setup/05_download_aitod_v2_full.sh "<link>"
#
#  <link> = the Google Drive link of the AI-TOD-v2 annotations at the top
#  of the README of https://github.com/Chasel-Tsui/mmdet-aitod (a folder
#  or a single file; the DQ-DETR repository github.com/hoiliu-0801/DQ-DETR
#  links a folder with the same files). Copy it from the web page.
#  Files go to a NEW folder $AITOD_V2_FULL_ROOT (= /home/ashutosh/
#  AITOD_v2_full); nothing is written into the existing dataset folder.
#  Light (a few hundred MB), run it on the login node. Safe to re-run.
#  If Google Drive refuses ("too many users have viewed or downloaded"):
#  open the link in a browser on your PC, download the files, copy them
#  with  scp <files> ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/AITOD_v2_full/
#  and run this script again with the word  check  instead of a link.
# =====================================================================
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
LINK="${1:?usage: bash setup/05_download_aitod_v2_full.sh "<google drive link>"   (or: check)}"
mkdir -p "$LOG_DIR" "$AITOD_V2_FULL_ROOT"
LOG="$LOG_DIR/download_aitod_v2_full_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
[ -f "$VENV_DIR/.btp_env_complete" ] || { echo "Run setup/01_create_env.sh first"; exit 1; }
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cd "$AITOD_V2_FULL_ROOT"
if [ "$LINK" != "check" ]; then
    echo "== downloading from Google Drive into $AITOD_V2_FULL_ROOT"
    if [[ "$LINK" == *"/folders/"* ]]; then
        nice -n 19 gdown --folder --remaining-ok "$LINK"
    else
        nice -n 19 gdown --fuzzy "$LINK"
    fi
fi
echo "== unpacking archives (if any)"
for z in $(find . -maxdepth 3 -name '*.zip'); do
    if [ ! -f "$z.unpacked" ]; then
        nice -n 19 ionice -c3 unzip -n -q "$z" -d "$(dirname "$z")"
        touch "$z.unpacked"
    fi
done
echo "== checking the label files"
nice -n 19 python3 - "$AITOD_V2_FULL_ROOT" "$DATASET_ROOT" <<'PYEOF'
import json, os, sys
root, data = sys.argv[1], sys.argv[2]
js = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
      if f.lower().endswith('.json')]
print('  json files found:')
for j in sorted(js):
    print('   ', os.path.relpath(j, root))
def pick(must, must_not=()):
    c = [j for j in js if all(w in j.lower() for w in must)
         and not any(w in j.lower() for w in must_not)]
    return sorted(c, key=len)[0] if c else None
tv = pick(['trainval', 'v2'])
te = pick(['test', 'v2'], ['trainval'])
if not tv or not te:
    sys.exit('  could not find a "trainval ... v2" and a "test ... v2" json. '
             'If the files are named differently, rename them so that their '
             'names contain trainval / test and v2, then run with: check')
names = {}
for dp, _, fs in os.walk(data):
    for f in fs:
        names[f] = dp
for label, path in (('trainval', tv), ('test', te)):
    a = json.load(open(path))
    cats = sorted(c['name'] for c in a['categories'])
    miss = [im['file_name'] for im in a['images'] if im['file_name'] not in names]
    print(f'  {label}: {os.path.relpath(path, root)}: {len(a["images"])} '
          f'images, {len(a["annotations"])} boxes, classes {cats}; '
          f'{len(miss)} images not found in {data}')
    if len(cats) != 8:
        sys.exit(f'  {label}: expected the 8 AI-TOD classes')
    if miss:
        sys.exit(f'  {label}: images missing in {data}, e.g. {miss[:3]}')
print('  OK')
PYEOF
echo
echo "==================================================================="
echo " AI-TOD-v2 labels READY in $AITOD_V2_FULL_ROOT"
echo " the trainval -> test experiments (aitodtest_*) can now run"
echo "==================================================================="
