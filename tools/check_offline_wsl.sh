#!/usr/bin/env bash
# Run as an ordinary WSL user. The child sees the project drive and no network.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$(pwd -P)
if [[ $EUID == 0 || ! $root =~ ^/mnt/([a-z])/ || ! -f .git/HEAD ]]; then
    echo 'Run from a standalone repository on a Windows drive as a non-root WSL user.' >&2
    exit 2
fi
drive="/mnt/${BASH_REMATCH[1]}"
mountpoint -q "$drive"
python_bin="${RF_CPU_PYTHON:-$(command -v python3)}"
exec unshare --user --map-root-user --mount --net --propagation private -- \
    env -i HOME="$HOME" LANG=C.UTF-8 PATH=/usr/bin:/bin GIT_OPTIONAL_LOCKS=0 \
    GIT_TERMINAL_PROMPT=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 CODEX_HOOK=0 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    RF_CPU_PYTHON="${RF_CPU_PYTHON:-}" PYTHONPATH="${RF_CPU_PATH:-}" \
    bash -eu -o pipefail -s -- "$drive" "$python_bin" <<'ISOLATED'
test "$(findmnt -n -o PROPAGATION /)" = private
for other in /mnt/[a-z]; do
    if [[ "$other" != "$1" ]] && mountpoint -q "$other"; then
        mount -t tmpfs -o size=4k,mode=000,ro,noexec,nodev,nosuid rf-mask "$other"
        test "$(stat -f -c %T "$other")" = tmpfs
    fi
done
py="$2"
"$py" -B - "$1" <<'PY'
import socket, sys
from pathlib import Path
visible = [str(p) for p in Path("/mnt").glob("[a-z]") if p.is_dir() and any(p.iterdir())]
interfaces = [name for _, name in socket.if_nameindex()]
print("Visible drives", visible, "network interfaces", interfaces, flush=True)
assert visible == [sys.argv[1]] and interfaces == ["lo"]
print("Python", sys.version.split()[0], flush=True)
if sys.version_info < (3, 12):
    sys.exit("Use Python 3.12 or 3.13 for the recorded numerical checks.")
PY
test "$(git rev-parse --absolute-git-dir)" = "$PWD/.git"
test "$(git rev-parse --is-shallow-repository)" = false
test ! -e .git/objects/info/alternates
git log -1 --format='%h %s'
git fsck --full --strict --no-dangling
"$py" -B tools/check.py
PYTHONPATH="scripts${PYTHONPATH:+:$PYTHONPATH}" "$py" -B -m p08.v3_after_test
"$py" -B tools/rf_accel_time.py data/accel20/observed.json
"$py" -B tools/rf_gain_gate20.py check
echo "PASS offline Git, evidence and tests"
if [[ -n "$RF_CPU_PYTHON" ]]; then
    "$py" -B tools/assets.py
    "$py" -B studies/adaptive/verify.py --raw
    for f in local/restart/{fixed,stock}.pt data/rf_tolerance/{coupled,peak}.npz; do
        test -s "$f" || { echo "Missing input $f" >&2; exit 1; }
    done
    "$py" -B tools/restart_weights.py
    "$py" -B tools/rf_tolerance_summary.py --raw-dir data/rf_tolerance | grep 'verified'
    "$py" -B tools/rf_opportunity20.py check
    "$py" -B tools/rf_gain_gate20.py replay
    "$py" -B tools/budget_replay.py --check
    "$py" -B tools/replay.py
    echo "PASS offline CPU replays"
fi
ISOLATED
