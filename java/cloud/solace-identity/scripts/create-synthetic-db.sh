#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
root="$PWD"
java="${JAVA_HOME:+$JAVA_HOME/bin/}java"
jar=$(find "$HOME/.m2/repository/com/h2database/h2" -name 'h2-*.jar' ! -name '*sources*' ! -name '*javadoc*' | sort | tail -1)
[ -n "$jar" ] || { echo 'H2 dependency not cached' >&2; exit 1; }
dir=$(mktemp -d "${TMPDIR:-/tmp}/solace-identity-synthetic.XXXXXXXX")
url="jdbc:h2:file:$dir/identity;MODE=MySQL;DATABASE_TO_LOWER=TRUE"
run_script() {
  "$java" -cp "$jar" org.h2.tools.RunScript -url "$url" -user sa -script "$1"
}
run_script "$root/cloud/solace-identity/src/main/resources/db/migration/V1__identity.sql"
run_script "$root/cloud/solace-tcc/src/main/resources/tcc/schema.sql"
run_script "$root/cloud/solace-identity/scripts/synthetic-seed.sql"
if [ "${1:-}" = "--mapping-rehearsal" ]; then
  run_script "$root/cloud/solace-identity/scripts/synthetic-mapping.sql"
fi
printf 'SOLACE_IDENTITY_JDBC_URL=%s\n' "$url"
