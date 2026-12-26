"""Starts a private server on a spare port and checks its limits. Uses its own data folder."""
import json, os, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request as u
sys.path[:0] = [".", "tests"]
from run_case import cfg, setup

s = socket.socket(); s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]; s.close()
B, DATA = f"http://localhost:{PORT}", tempfile.mkdtemp()


def req(path, body=None, raw=None, **h):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    r = u.Request(B + path, data, {"content-type": "application/json", **{k.replace("_", "-"): v for k, v in h.items()}})
    try:
        with u.urlopen(r, timeout=120) as x:
            t = x.read()
            return x.status, json.loads(t) if t[:1] in b"{[" else t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except OSError:
        return 0, "hung up"   # an oversized upload is refused without reading it


def form(data):
    return dict(raw=b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.step"\r\n\r\n' + data + b"\r\n--b--\r\n", content_type="multipart/form-data; boundary=b")


def start():
    p = subprocess.Popen([sys.executable, "-m", "topopt.server", "--no-browser", "--port", str(PORT), "--allow-host", "tendril.example"], env={**os.environ, "TENDRIL_DATA": DATA})
    for _ in range(60):
        try:
            u.urlopen(B, timeout=1); return p
        except OSError:
            time.sleep(.5)
    raise SystemExit("server did not start")


srv = start()
try:
    assert req("/", Host="evil.example")[0] == 400 and req("/", Host="tendril.example")[0] == 200
    code, part = req("/api/sample", {}); assert code == 200, part
    body = dict(part=part["id"], name="a.step", setup=setup, cfg=dict(cfg(device="cpu"), threads=2))
    assert req("/api/stop", {}, Origin="http://evil.example")[0] == 403
    code, msg = req("/api/upload", **form(b"hello")); assert code == 400 and "readable" in msg, msg
    assert req("/api/upload", **form(b"x" * 101_000_000))[0] in (413, 0)
    assert req("/api/run", {})[0] == 400
    assert req("/api/stop", {}, Origin="https://tendril.example")[0] == 200   # the proxy name given with --allow-host
    code, plan = req("/api/meshplan", {"part": part["id"], "cfg": dict(cfg(resolution="auto"), device="cpu")})
    assert code == 200 and plan["auto"] and plan["device"] == "cpu" and not plan["coarse"], plan
    assert req("/api/meshplan", {"part": part["id"], "cfg": {}})[0] == 400
    code, msg = req("/api/premesh", {**body, "cfg": {**body["cfg"], "resolution": "x"}}); assert code == 400 and "Mesh size" in msg, msg
    out = []
    th = [threading.Thread(target=lambda: out.append(req("/api/premesh", body)[0])) for _ in range(4)]
    [t.start() for t in th]; [t.join() for t in th]; assert out == [200] * 4, out
    out = []
    th = [threading.Thread(target=lambda: out.append(req("/api/run", body)[0])) for _ in range(4)]
    [t.start() for t in th]; [t.join() for t in th]; assert sorted(out) == [200, 409, 409, 409], out
    while not any(e["type"] == "iter" for e in req("/api/job")[1]["events"]): time.sleep(.5)
    req("/api/stop", {})
    while req("/api/job")[1]["state"] == "running": time.sleep(.3)
    j = req("/api/job")[1]; assert j["state"] == "cancelled", j["state"]
    srv.terminate(); srv.wait(); srv = start()
    k = req("/api/job")[1]; assert k["id"] == j["id"] and k["frames"] == j["frames"]
    assert req("/api/run", body)[0] == 200; req("/api/stop", {})
    print("ok")
finally:
    srv.terminate()
