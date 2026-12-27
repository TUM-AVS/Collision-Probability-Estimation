#!/bin/sh
# Without arguments: 1) the authors' two benchmark scripts, numpy and torch; 2) comparison with the paper and an independent reference.
# "fixes": the checks behind the remarks of the pull request, on the released code and on a copy with suggested_fixes.patch.
set -e
if [ "$1" = fixes ]; then
  copy=$(mktemp -d)
  cp -r /opt/app/src "$copy/src"
  patch -d "$copy" -p1 < /opt/demo/suggested_fixes.patch
  python /opt/demo/check_fixes.py released
  PYTHONPATH="$copy/src" python /opt/demo/check_fixes.py patched
  exit 0
fi
state_coll_prob --use_torch
traj_coll_prob --use_torch
exec python /opt/demo/evaluate.py "$@"
