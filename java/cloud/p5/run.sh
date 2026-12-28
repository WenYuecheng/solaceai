#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
state="$dir/.local"
[[ -f "$state/owner" && -f "$state/compose.env" ]] || { echo "Run init.sh first." >&2; exit 1; }
project="$(cat "$state/owner")"
[[ "$project" =~ ^solace-p5-[a-f0-9]{12}$ ]] || { echo "Invalid project marker." >&2; exit 1; }
grep -qx "P5_PROJECT=$project" "$state/compose.env" || { echo "Project mismatch." >&2; exit 1; }
# Ignore ambient Compose variables and business credentials.
compose() {
  if [[ -f "$state/trace-agent" ]]; then
    local agent
    agent="$(cat "$state/trace-agent")"
    env -i PATH="$PATH" HOME="$HOME" P5_SKYWALKING_AGENT_DIR="$agent" docker compose --project-name "$project" \
      --env-file "$state/compose.env" -f "$dir/compose.yml" -f "$dir/tracing.yml" --profile tracing "$@"
  else
    env -i PATH="$PATH" HOME="$HOME" docker compose --project-name "$project" \
      --env-file "$state/compose.env" -f "$dir/compose.yml" "$@"
  fi
}
case "${1:-}" in
  trace-enable)
    [[ ! -e "$state/trace-agent" ]] || { echo "Tracing already configured." >&2; exit 1; }
    [[ -n "${2:-}" && -f "$2/skywalking-agent.jar" ]] || { echo "Provide the unpacked SkyWalking 9.5.0 agent directory." >&2; exit 1; }
    (cd "$2" && pwd) > "$state/trace-agent"
    if ! compose config --quiet; then rm -- "$state/trace-agent"; exit 1; fi
    ;;
  trace-disable)
    echo "Run down before disabling tracing." >&2
    exit 1
    ;;
  config) compose config --quiet ;;
  up) compose config --quiet; compose up -d --build --wait --wait-timeout 600 ;;
  health) compose ps; curl --noproxy '*' -fsS http://127.0.0.1:38080/actuator/health; echo ;;
  verify)
    compose ps --status running --services | python3 -c 'import sys; got=set(sys.stdin.read().split()); expected=set("consul nacos rabbit seata config compute identity knowledge tenant care notify gateway".split()); missing=expected-got; sys.exit("Missing: "+str(sorted(missing)) if missing else 0)'
    curl --noproxy '*' -fsS http://127.0.0.1:38080/actuator/health | python3 -c 'import json,sys; assert json.load(sys.stdin)["status"]=="UP"'
    compose exec -T consul consul catalog services | python3 -c 'import sys; got=set(sys.stdin.read().split()); expected=set("solace-gateway solace-tenant solace-identity solace-care solace-knowledge solace-notify".split()); assert expected<=got, sorted(expected-got)'
    echo "Health and service registration verified."
    ;;
  down) compose down --volumes --timeout 30; rm -f -- "$state/trace-agent" ;;
  *) echo "Usage: $0 config|up|health|verify|down|trace-enable AGENT_DIR" >&2; exit 2 ;;
esac
