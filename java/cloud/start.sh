#!/bin/sh
set -eu
if [ -n "${CONFIG_GIT_SEED_DIR:-}" ]; then
  source_dir="$(mktemp -d /tmp/solace-config-source.XXXXXX)"
  cp -R "$CONFIG_GIT_SEED_DIR/." "$source_dir/"
  chmod -R u+rwX "$source_dir"
  export CONFIG_GIT_URI="file://$source_dir"
fi
export HOME="${HOME:-/tmp}"
exec java "-Duser.home=$HOME" -jar /app/app.jar
