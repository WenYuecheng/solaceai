import json
import os
import urllib.error
import urllib.request

base = "http://127.0.0.1:" + os.environ["TCC_TENANT_PORT"]
secret = os.environ["SOLACE_INTERNAL_SECRET"]
body = dict(openingId="synthetic-open", tenantId="synthetic-school", accountId="admin",
            schoolCode="S1", schoolName="Synthetic School")

def request(path, data=None, authorized=True):
    headers = {"Content-Type": "application/json"}
    if authorized:
        headers["X-Solace-Internal-Secret"] = secret
    req = urllib.request.Request(base + path, headers=headers,
                                 data=json.dumps(data).encode() if data is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=70) as res:
            return res.status, res.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""

def opening(data):
    status, content = request("/internal/onboard", data)
    assert status == 200, status
    return json.loads(content)["state"]

assert request("/internal/onboard", body, False)[0] == 403
assert opening(body) == "READY"
assert opening(body) == "READY"
assert request("/internal/onboard", dict(body, accountId="other"))[0] == 409
assert request("/internal/tenants/synthetic-school/ready") == (200, "true")
assert request("/internal/tenants/unknown/ready") == (200, "false")
assert opening(dict(body, openingId="synthetic-conflict", schoolCode="S2")) == "CANCELLED"
assert request("/internal/tenants/synthetic-school/ready") == (200, "true")
assert request("/internal/openings/synthetic-open/reconcile", {}) == (200, "READY")
print("TCC HTTP assertions passed: 9")
