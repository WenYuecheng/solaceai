#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/solace-p5-ui.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
# Copy tracked frontend files only; never copy local env files or build outputs.
python3 - "$root" "$tmp" <<'PY'
import pathlib, shutil, subprocess, sys
root, dest = map(pathlib.Path, sys.argv[1:])
files = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "frontend"]).split(b"\0")
for raw in files:
    if not raw:
        continue
    rel = pathlib.Path(raw.decode())
    if any(p.startswith(".env") or p in ("node_modules", "dist", "test-results") for p in rel.parts):
        continue
    src = root / rel
    if src.is_symlink():
        raise SystemExit("Unexpected symlink: " + str(rel))
    target = dest / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
PY
cd "$tmp/frontend"
pnpm install --offline --frozen-lockfile --ignore-scripts
export VITE_P3_ENABLED=true VITE_P4_ENABLED=true VITE_LEGACY_UI=false
if [[ ${1:-build} == dev ]]; then
  case "${2:-}" in
    compose) port=38080 ;;
    *) echo "Usage: $0 dev compose" >&2; exit 2 ;;
  esac
  SOLACE_GATEWAY_URL="http://127.0.0.1:$port" pnpm dev --host 127.0.0.1 --port 35173 --strictPort
  exit
fi
[[ ${1:-build} == build ]] || { echo "Usage: $0 [build|dev compose]" >&2; exit 2; }
pnpm build
VITE_LEGACY_UI=true pnpm build
