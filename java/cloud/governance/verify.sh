#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Integration tests are opt-in and only accept a loopback Nacos address.
# Set SOLACE_TEST_NACOS_ADDR and SOLACE_TEST_SEATA=true explicitly for live tests.
mvn -B -f cloud/solace-framework/pom.xml -Pseata-client clean test
