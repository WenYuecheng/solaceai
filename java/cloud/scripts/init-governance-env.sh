#!/usr/bin/env bash
set -euo pipefail
cloud="$(cd "$(dirname "$0")/.." && pwd)"
envfile="$cloud/.env"
if [[ -e "$envfile" ]]; then
  echo "Refusing to overwrite $envfile" >&2
  exit 1
fi
umask 077
token="$(openssl rand -base64 48)"
key="$(openssl rand -hex 16)"
value="$(openssl rand -hex 32)"
cat > "$envfile" <<ENV
NACOS_AUTH_TOKEN=$token
NACOS_AUTH_IDENTITY_KEY=$key
NACOS_AUTH_IDENTITY_VALUE=$value
SOLACE_GOVERNANCE_NACOS_SERVER_ADDR=nacos:8848
ENV
echo "Created $envfile"
