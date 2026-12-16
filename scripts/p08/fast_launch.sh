#!/bin/bash
# Called from the original cb4921852235 runtime for an unissued phase-1 fit.
set -euo pipefail
[[ $# == 6 && $1 =~ ^P04-dev-P8-fit-[a-z]+-[0-9]{4}$ && $6 == /* ]]
backend_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
base_rev=cb492185223528d1cd6bb95f3f61f1c129f7e9f2
[[ $(pwd -P) == /root/autodl-tmp/MCP-RL-p04-cb4921852235 ]]
[[ ${P04_SHA:-$base_rev} == "$base_rev" && ${CODEX_HOOK:-0} == 0 ]]
export P04_SHA="$base_rev" CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 GIT_OPTIONAL_LOCKS=0
# The frozen environment setup predates nounset and may read unset variables.
set +u
source scripts/autodl_d57_env.sh
set -u
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1
export W61_POOL=/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool
exec python -B -u "$backend_dir/fast_lease.py" "$@"
