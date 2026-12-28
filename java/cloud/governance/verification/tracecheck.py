"""Send one synthetic request to a local test gateway and check trace privacy."""
import argparse
import http.client
import pathlib
import re
import time
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("--trace", type=pathlib.Path, required=True)
parser.add_argument("--log", type=pathlib.Path, required=True)
parser.add_argument("--port", type=int, default=28080)
args = parser.parse_args()
if not 1024 <= args.port <= 65535:
    parser.error("port must be between 1024 and 65535")

marker = "review-" + uuid.uuid4().hex
connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=6)
try:
    connection.request("POST", "/api/auth/logout?q=" + marker + "-query",
                       ('{"synthetic":"' + marker + '-body"}').encode(),
                       {"Cookie": "solace_session=" + marker + "-cookie",
                        "Authorization": "Bearer " + marker + "-auth",
                        "X-Requested-With": "SolaceAI", "Content-Type": "application/json",
                        "X-Request-Id": marker + "-request", "sw8": marker + "-sw8"})
    response = connection.getresponse()
    rid = response.getheader("X-Request-Id")
    response.read()
    assert response.status == 200 and rid and str(uuid.UUID(rid)) == rid
finally:
    connection.close()

for _ in range(24):
    time.sleep(0.5)
    logs = args.log.read_text() if args.log.exists() else ""
    raw = args.trace.read_bytes() if args.trace.exists() else b""
    match = re.search(r"requestId=" + re.escape(rid) + r" traceId=(\S+)", logs)
    if match and match.group(1) != "unavailable" and match.group(1).encode() in raw and rid.encode() in raw:
        break
else:
    raise AssertionError("Trace ID and request ID were not found in the synthetic segment")

assert b"gateway.request" in raw
assert marker.encode() not in raw and marker not in logs
print("Synthetic trace and request IDs matched. No synthetic sensitive markers found.")
