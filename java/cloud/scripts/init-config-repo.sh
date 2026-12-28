#!/usr/bin/env bash
set -euo pipefail
cloud="$(cd "$(dirname "$0")/.." && pwd)"
repo="$cloud/.local/config-repo"
if [[ -e "$repo" ]]; then
  echo "Config repository already exists: $repo"
  exit 0
fi
mkdir -p "$repo"
cp "$cloud"/config-repo/*.yml "$repo/"
git -C "$repo" init -b main -q
git -C "$repo" config user.name "Local config"
git -C "$repo" config user.email "local-config@example.invalid"
git -C "$repo" add .
git -C "$repo" commit -qm "Initial local configuration"
echo "Created $repo"
