#!/usr/bin/env python3
"""Destructive only to this run's own registrations in a dedicated dev Consul."""
import http.client
import http.server
import json
import os
import signal
import threading
import time
import uuid

CONSUL = 28500
GATEWAY = 28080
LEGACY = 28081
STUB = 28082
NODE = "solace-p1-acceptance"
CLOSED = threading.Event()
POSTS = 0
OWNED = {}


def call(port, path, method="GET", body=None, headers=None):
    # Fixed numeric loopback, no proxy environment, redirects, or caller-supplied URLs.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=6)
    try:
        data = json.dumps(body).encode() if body is not None else None
        h = dict(headers or {})
        if data is not None:
            h["Content-Type"] = "application/json"
        connection.request(method, path, data, h)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def consul(path, method="GET", body=None):
    status, data = call(CONSUL, path, method, body)
    if status != 200:
        raise RuntimeError(f"Consul {method} {path}: HTTP {status}")
    return json.loads(data) if data else None


def preflight():
    if os.environ.get("SOLACE_P1_ISOLATED") != "YES":
        raise RuntimeError("Set SOLACE_P1_ISOLATED=YES only for a dedicated isolated dev environment")
    info = consul("/v1/agent/self")
    if info.get("Config", {}).get("NodeName") != NODE:
        raise RuntimeError(f"Expected dedicated Consul node {NODE}")
    agent = consul("/v1/agent/services")
    catalog = consul("/v1/catalog/services")
    if set(catalog) - {"consul"} or any(s.get("Service") != "consul" for s in agent.values()):
        raise RuntimeError("Existing service registrations found; refusing to modify Consul")
    status, body = call(LEGACY, "/actuator/health")
    if status != 200 or json.loads(body).get("status") != "UP":
        raise RuntimeError("Loopback legacy health check failed")
    if call(LEGACY, "/api/profile", headers={"Cookie": "solace_session=synthetic-invalid"})[0] != 401:
        raise RuntimeError("Legacy must reject the synthetic invalid session")
    status, body = call(GATEWAY, "/gateway/info")
    if status != 200 or "configRevision" not in json.loads(body):
        raise RuntimeError("Loopback gateway is unavailable")


def register(label, port):
    service_id = f"solace-p1-acceptance-{uuid.uuid4()}-{label}"
    if service_id in consul("/v1/agent/services"):
        raise RuntimeError("Unexpected service ID collision")
    OWNED[service_id] = port
    print(f"Registering owned ID {service_id} on loopback port {port}", flush=True)
    consul("/v1/agent/service/register", "PUT", {
        "ID": service_id, "Name": "solace-legacy", "Address": "127.0.0.1", "Port": port,
        "Check": {"HTTP": f"http://127.0.0.1:{port}/actuator/health",
                  "Interval": "1s", "Timeout": "500ms"},
    })
    return service_id


def deregister(service_id):
    port = OWNED[service_id]
    current = consul("/v1/agent/services").get(service_id)
    if current is not None:
        if (current.get("Service"), current.get("Address"), current.get("Port")) != (
                "solace-legacy", "127.0.0.1", port):
            raise RuntimeError("Registration changed; refusing to deregister it")
        consul("/v1/agent/service/deregister/" + service_id, "PUT")
    del OWNED[service_id]


def wait_passing(expected):
    deadline = time.monotonic() + 12
    start = time.monotonic()
    while time.monotonic() < deadline:
        entries = consul("/v1/health/service/solace-legacy?passing=true")
        ids = {e["Service"]["ID"] for e in entries}
        if ids - set(OWNED):
            raise RuntimeError("Unexpected foreign legacy registration")
        if ids == set(expected):
            print(f"Passing instances {len(ids)} after {time.monotonic() - start:.3f}s")
            return
        time.sleep(.15)
    raise RuntimeError("Consul health propagation timed out")


class StubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"UP"}')

    def do_POST(self):
        global POSTS
        if self.path != "/api/chat/stream":
            self.send_error(404)
            return
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        POSTS += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for i in range(250):
                self.wfile.write(f"data: {i}\n\n".encode())
                self.wfile.flush()
                time.sleep(.1)
        except (BrokenPipeError, ConnectionResetError):
            CLOSED.set()


def sample():
    return {call(GATEWAY, "/api/profile", headers={
        "Cookie": "solace_session=synthetic-invalid", "X-User-Id": "forged"
    })[0] for _ in range(8)}


def stream():
    connection = http.client.HTTPConnection("127.0.0.1", GATEWAY, timeout=6)
    start = time.monotonic()
    try:
        connection.request("POST", "/api/chat/stream", b'{"synthetic":true}', {
            "Cookie": "solace_session=synthetic-invalid", "X-Requested-With": "SolaceAI",
            "Content-Type": "application/json",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"SSE HTTP {response.status}")
        for i in range(121):
            if response.readline() != f"data: {i}\n".encode() or response.readline() != b"\n":
                raise RuntimeError(f"Unexpected SSE event {i}")
            if i == 0:
                first = time.monotonic() - start
                print(f"First event {first:.3f}s")
                if first >= 2:
                    raise RuntimeError("First event delayed")
        print(f"121 events in {time.monotonic() - start:.3f}s")
        cancel = time.monotonic()
        response.close()
    finally:
        connection.close()
    if not CLOSED.wait(3) or POSTS != 1:
        raise RuntimeError(f"Cancellation or single POST check failed, posts={POSTS}")
    print(f"Upstream cancellation {time.monotonic() - cancel:.3f}s, posts={POSTS}")


def main():
    preflight()
    # Bind before registering anything. An occupied port causes a safe failure.
    server = http.server.ThreadingHTTPServer(("127.0.0.1", STUB), StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        real = register("legacy", LEGACY)
        stub = register("stub", STUB)
        wait_passing([real, stub])
        if sample() != {200, 401}:
            raise RuntimeError("Expected both synthetic stub and legacy responses")
        deregister(stub)
        wait_passing([real])
        if sample() != {401}:
            raise RuntimeError("Removed instance still receiving requests")
        if call(GATEWAY, "/gateway/legacy-health")[0] != 200:
            raise RuntimeError("Feign health check failed")
        if call(GATEWAY, "/api/admin/alerts", headers={"X-Internal-Role": "admin"})[0] != 401:
            raise RuntimeError("Forged identity accepted")
        deregister(real)
        stub = register("stream", STUB)
        wait_passing([stub])
        stream()
    finally:
        try:
            for service_id in list(OWNED):
                try:
                    deregister(service_id)
                except Exception as error:
                    print(f"Cleanup failed for owned ID {service_id}: {error}")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
    if OWNED:
        raise RuntimeError("Some owned registrations remain; inspect the printed IDs")
    print("Local acceptance passed")


if __name__ == "__main__":
    def stop_on_term(_signum, _frame):
        raise KeyboardInterrupt("Termination requested")

    signal.signal(signal.SIGTERM, stop_on_term)
    main()
