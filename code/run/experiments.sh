#!/usr/bin/env bash
# List the experiment groups and the experiments that can be submitted,
# with the switches each one turns ON (all other switches OFF; all OFF = v1).
#   bash run/experiments.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
cd "$REPO_DIR" && python3 -B - <<'PYEOF'
from aitod.common import (EXPERIMENTS, EXPERIMENT_GROUPS, IMPROVE,
                          IMPROVE_IDS, improve_tag)
print('GROUPS (one job runs all members in this order):')
for g, members in EXPERIMENT_GROUPS.items():
    print(f'  {g}: ' + ' -> '.join(members))
print()
print('EXPERIMENTS:')
for name, e in EXPERIMENTS.items():
    if isinstance(e['improve'], str):
        # 'BEST_AITOD' / 'BEST_COCO': a named switch set, resolved only when
        # the experiment is run (common.get_experiment); tenth audit LOW-1
        tag = f"<{e['improve']}>"
    else:
        imp = dict(IMPROVE); imp.update(e['improve'])
        tag = improve_tag(imp)
    print(f"{name:28s} {e['dataset']:6s} {','.join(e['settings']):34s} "
          f"ON: {tag}")
PYEOF
