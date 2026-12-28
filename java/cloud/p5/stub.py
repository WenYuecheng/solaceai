"""Synthetic HTTP fixtures; bind only to loopback. No model or external calls."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

collections = {}
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value, status=200):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"status": "synthetic"}, 200 if self.path == "/health" else 404)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2_000_000:
                return self.reply({}, 400)
            body = json.loads(self.rfile.read(size))
            if self.path == "/v1/chat/completions":
                model = body["model"]
                if model not in ("solace-emotion", "solace-response"):
                    return self.reply({}, 400)
                content = "正常" if model == "solace-emotion" else "这是隔离演练的合成回复。"
                if body.get("stream"):
                    data = ("data: " + json.dumps({"model": model, "choices": [
                        {"delta": {"content": content}}]}, ensure_ascii=False) +
                        "\n\ndata: [DONE]\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self.reply({"model": model, "choices": [{"message": {"content": content}}]})
            if self.path == "/embed":
                n = len(body["texts"])
                return self.reply({"dense": [[1.0] + [0.0] * 1023 for _ in range(n)],
                                   "sparse": [{"1": 1.0} for _ in range(n)]})
            if self.path == "/rerank":
                return self.reply({"results": [{"index": i, "relevance_score": 1.0 / (i + 1)}
                                               for i in range(len(body["texts"]))]})
            if self.path.startswith("/v2/vectordb/"):
                op = self.path.removeprefix("/v2/vectordb/")
                name = body["collectionName"]
                if not name.startswith("solace_"):
                    return self.reply({}, 400)
                with lock:
                    if op == "collections/has":
                        data = {"has": name in collections}
                    elif op == "collections/create":
                        collections.setdefault(name, {})
                        data = {}
                    elif name not in collections:
                        return self.reply({"code": 1}, 200)
                    elif op == "entities/upsert":
                        for row in body["data"]:
                            collections[name][row["id"]] = row
                        data = {}
                    elif op == "collections/load":
                        data = {}
                    elif op == "entities/hybrid_search":
                        import re
                        versions = set(re.findall(r'"([a-f0-9-]{36})"', body["search"][0]["filter"]))
                        data = [{"id": row["id"], "distance": 1.0}
                                for row in collections[name].values() if row["version"] in versions][:body["limit"]]
                    elif op == "entities/delete":
                        import re
                        versions = set(re.findall(r'"([a-f0-9-]{36})"', body["filter"]))
                        collections[name] = {k: v for k, v in collections[name].items() if v["version"] not in versions}
                        data = {}
                    else:
                        return self.reply({"code": 1}, 200)
                return self.reply({"code": 0, "data": data})
            return self.reply({}, 404)
        except (KeyError, TypeError, ValueError):
            self.reply({}, 400)


if __name__ == "__main__":
    import os
    # Each endpoint is bound to the same network namespace as the Java clients.
    ports = [int(p) for p in os.environ.get("P5_STUB_PORTS", "8091,19530,18181").split(",")]
    servers = [ThreadingHTTPServer(("127.0.0.1", port), Handler) for port in ports]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Event().wait()
