#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
state="$dir/.local"
if [[ -e "$state" ]]; then
  echo "State already exists; use run.sh down and remove.sh before reinitializing." >&2
  exit 1
fi
umask 077
mkdir "$state"
python3 - "$state" <<'PY'
import base64, pathlib, secrets, sys
state = pathlib.Path(sys.argv[1])
project = "solace-p5-" + secrets.token_hex(6)
values = {
    "P5_PROJECT": project,
    "P5_INTERNAL_SECRET": secrets.token_hex(32),
    "P5_RABBIT_PASSWORD": secrets.token_hex(24),
    "P5_NACOS_TOKEN": base64.b64encode(secrets.token_bytes(64)).decode(),
}
(state / "compose.env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
(state / "owner").write_text(project + "\n")
PY
mkdir "$state/config-repo"
cp "$dir/../config-repo/solace-gateway.yml" "$state/config-repo/"
git -C "$state/config-repo" init -q -b main
git -C "$state/config-repo" -c user.name='P5 local' -c user.email='p5@example.invalid' add .
git -C "$state/config-repo" -c user.name='P5 local' -c user.email='p5@example.invalid' commit -qm 'Synthetic P5 config'
# The unprivileged config container must be able to copy this non-secret seed.
chmod -R a+rX "$state/config-repo"
echo "Created isolated P5 configuration."
