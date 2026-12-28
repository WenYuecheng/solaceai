#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
jar="$root/cloud/solace-config/target/solace-config-0.1.0.jar"
test -f "$jar" || { echo "Build config jar first" >&2; exit 1; }
tmp="$(mktemp -d)"
pid=""
cleanup() {
  if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
  chmod -R u+w "$tmp" 2>/dev/null || true
  rm -rf "$tmp"
}
trap cleanup EXIT
mkdir "$tmp/repo"
git -C "$tmp/repo" init -b main -q
git -C "$tmp/repo" config user.name "Config verification"
git -C "$tmp/repo" config user.email "config-test@example.invalid"
cp "$root/cloud/config-repo/solace-gateway.yml" "$tmp/repo/"
git -C "$tmp/repo" add solace-gateway.yml
git -C "$tmp/repo" commit -qm v1
chmod -R a-w "$tmp/repo"
cp -R "$tmp/repo" "$tmp/workrepo"
chmod -R u+rwX "$tmp/workrepo"
CONFIG_GIT_URI="file://$tmp/workrepo" CONFIG_GIT_BASEDIR="$tmp/cache" CONFIG_PORT=18888 java -jar "$jar" > "$tmp/server.log" 2>&1 &
pid=$!
url=http://127.0.0.1:18888/solace-gateway/default/main
for ((i=0; i<90; i++)); do
  if curl -fsS "$url" > "$tmp/response.json" 2>/dev/null; then break; fi
  if ! kill -0 "$pid" 2>/dev/null; then cat "$tmp/server.log" >&2; exit 1; fi
  sleep 1
done
check_revision() {
  curl -fsS "$url" > "$tmp/response.json"
  python3 - "$tmp/response.json" "$1" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
values = [p["source"].get("solace.gateway.config-revision") for p in data["propertySources"]]
assert sys.argv[2] in values, (sys.argv[2], values)
print("revision", sys.argv[2], "git", data.get("version"))
PY
}
check_revision v1
sed 's/config-revision: v1/config-revision: v2/' "$tmp/workrepo/solace-gateway.yml" > "$tmp/next"
mv "$tmp/next" "$tmp/workrepo/solace-gateway.yml"
git -C "$tmp/workrepo" commit -qam v2
check_revision v2
git -C "$tmp/workrepo" revert --no-edit HEAD >/dev/null
check_revision v1
