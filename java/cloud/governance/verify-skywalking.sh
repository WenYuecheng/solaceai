#!/usr/bin/env bash
set -euo pipefail
: "${SKYWALKING_AGENT_HOME:?Set to the unpacked SkyWalking 9.5.0 agent directory}"
cd "$(dirname "$0")/../.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/config" "$tmp/activations" "$tmp/plugins" "$tmp/logs"
cp "$SKYWALKING_AGENT_HOME/skywalking-agent.jar" "$tmp/"
cp "$SKYWALKING_AGENT_HOME/config/agent.config" "$tmp/config/"
cp "$SKYWALKING_AGENT_HOME/activations/apm-toolkit-trace-activation-9.5.0.jar" "$tmp/activations/"
export SOLACE_TEST_SKYWALKING=true SW_MOUNT_FOLDERS=activations
export SW_AGENT_NAME=solace-p1-test SW_AGENT_COLLECTOR_BACKEND_SERVICES=127.0.0.1:1
export SW_LOGGING_DIR="$tmp/logs" SW_AGENT_COLLECTOR_GRPC_CHANNEL_CHECK_INTERVAL=300
mvn -B -f cloud/solace-framework/pom.xml clean -Dtest=SkyWalkingAgentTest "-DargLine=-javaagent:$tmp/skywalking-agent.jar" test
