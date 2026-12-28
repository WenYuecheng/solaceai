#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${SEATA_NACOS_ADDR:?Set SEATA_NACOS_ADDR to the isolated Nacos address}"
: "${JAVA_HOME:?Set JAVA_HOME to JDK 21}"
JAVA="$JAVA_HOME/bin/java"
H2_JAR="${H2_JAR:-$HOME/.m2/repository/com/h2database/h2/2.4.240/h2-2.4.240.jar}"
test -f "$H2_JAR"
command -v python3 >/dev/null
tmp=$(mktemp -d "${TMPDIR:-/tmp}/solace-tcc.XXXXXX")
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if [[ "${KEEP_TCC_TEST_DIR:-0}" == 1 ]]; then
    echo "Synthetic test files: $tmp"
  else
    rm -rf "$tmp"
  fi
}
trap cleanup EXIT
export SOLACE_INTERNAL_SECRET
SOLACE_INTERNAL_SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))")
export TCC_TENANT_PORT="${TCC_TENANT_PORT:-38101}"
export TCC_IDENTITY_PORT="${TCC_IDENTITY_PORT:-38102}"
export TCC_KNOWLEDGE_PORT="${TCC_KNOWLEDGE_PORT:-38103}"
python3 - <<'PYPORT'
import os,socket
for name in ("TCC_TENANT_PORT","TCC_IDENTITY_PORT","TCC_KNOWLEDGE_PORT"):
    port=int(os.environ[name])
    with socket.socket() as sock:
        try: sock.bind(("127.0.0.1",port))
        except OSError: raise SystemExit(f"{name} is unavailable: {port}")
PYPORT
"$JAVA" -cp "$H2_JAR" org.h2.tools.RunScript -url "jdbc:h2:file:$tmp/identity;MODE=MySQL" -user sa -password "" -script cloud/solace-identity/src/main/resources/db/migration/V1__identity.sql
"$JAVA" -cp "$H2_JAR" org.h2.tools.Shell -url "jdbc:h2:file:$tmp/identity;MODE=MySQL" -user sa -password "" -sql "insert into identity_account values('admin','synthetic','synthetic-test-only-no-login','ACTIVE')" >/dev/null
start_service() {
  local name="$1" port="$2"
  shift 2
  "$JAVA" -jar "cloud/solace-$name/target/solace-$name-0.1.0.jar" \
    --spring.profiles.active=test --spring.cloud.config.enabled=false --spring.cloud.consul.enabled=false --server.address=127.0.0.1 \
    "--server.port=$port" "--spring.datasource.url=jdbc:h2:file:$tmp/$name;MODE=MySQL;DB_CLOSE_ON_EXIT=FALSE" "$@" >"$tmp/$name.log" 2>&1 &
  pids+=("$!")
}
wait_health() {
  python3 - "$1" <<'PY'
import sys,time,urllib.request
url='http://127.0.0.1:'+sys.argv[1]+'/actuator/health'
for _ in range(120):
    try:
        with urllib.request.urlopen(url,timeout=1) as r:
            if r.status==200: break
    except OSError: time.sleep(.5)
else: raise SystemExit('Service did not start: '+url)
PY
}
start_service identity "$TCC_IDENTITY_PORT"
start_service knowledge "$TCC_KNOWLEDGE_PORT"
wait_health "$TCC_IDENTITY_PORT"
wait_health "$TCC_KNOWLEDGE_PORT"
start_service tenant "$TCC_TENANT_PORT" \
  "--solace.identity.url=http://127.0.0.1:$TCC_IDENTITY_PORT" \
  "--solace.knowledge.url=http://127.0.0.1:$TCC_KNOWLEDGE_PORT"
wait_health "$TCC_TENANT_PORT"
if [[ ${1:-} == --p5 ]]; then
  python3 -B docs/delivery/P5/rehearsal/transaction.py
else
  python3 cloud/governance/p2/verify-tcc.py
fi
