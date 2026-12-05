#!/usr/bin/env bash
# =====================================================================
#  STEP 1 (V2) - environment: REUSE the venv of BTPYOLOAITOD, read-only
#    cd ~/BTPYOLOAITODV2 && bash setup/01_create_env.sh
#  BTPYOLOAITODV2 needs no new package (same pinned stack: torch 2.0.1,
#  mmengine 0.10.3, mmcv 2.0.0, mmdet 3.0.0, albumentations 1.3.1), so it
#  uses $VENV_DIR = /home/ashutosh/venvs/BTPYOLOAITOD as it is. This script
#  only CHECKS it; it never installs, upgrades or removes anything there.
#  (The original creation script is BTPYOLOAITOD/setup/01_create_env.sh.)
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
if [ ! -f "$VENV_DIR/.btp_env_complete" ]; then
    echo "ENVIRONMENT MISSING: $VENV_DIR/.btp_env_complete not found."
    echo "V2 does not create environments. Check VENV_DIR in config.env"
    echo "(it must be the BTPYOLOAITOD venv) and ask before creating one."
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python - <<'PYEOF'
import importlib, sys
want = {'torch': '2.0.1', 'mmengine': '0.10.3', 'mmcv': '2.0.0',
        'mmdet': '3.0.0', 'albumentations': '1.3.1'}
bad = []
for m, v in want.items():
    try:
        got = importlib.import_module(m).__version__
    except Exception as e:
        got = f'not importable ({e})'
    ok = got.split('+')[0] == v
    print(f'  {m:15s} {got:22s} {"OK" if ok else "EXPECTED " + v}')
    if not ok:
        bad.append(m)
import numpy, pycocotools  # noqa: F401  (used by the pipeline)
print('  numpy', numpy.__version__, '| pycocotools OK')
sys.exit(1 if bad else 0)
PYEOF
rc=$?
if [ $rc -eq 0 ]; then
    echo " ENVIRONMENT OK (reused read-only): $VENV_DIR"
else
    echo " ENVIRONMENT CHECK FAILED: versions differ from the pinned stack."
fi
exit $rc
