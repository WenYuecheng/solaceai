#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
state="$dir/.local"
[[ -f "$state/owner" ]] || { echo "No owned P5 state." >&2; exit 1; }
# Stop this project's containers and remove its volumes before deleting its local state.
"$dir/run.sh" down
rm -rf -- "$state"
echo "Removed P5 state."
