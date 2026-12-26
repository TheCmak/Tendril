"""Local web server: serves the UI, holds the current part and job, relays live events."""
import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import optimize, voxel
from .geometry import Part
from .spacemouse import Reader
from .worker import check_step, main as worker_main, pack

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("TENDRIL_DATA") or ROOT / "data")
PARTS, JOBS = DATA / "parts", DATA / "jobs"
KEEP_JOBS = 5
KEEP_PARTS = 20
MAX_UPLOAD = 100_000_000   # bytes
MAX_BODY = 2_000_000       # everything that is not a file
hosts = ["localhost", "127.0.0.1"]   # names this server answers to; --allow-host adds more
extra_hosts = []                     # the --allow-host names only
compute = threading.RLock()          # numba and the CAD kernel are not safe to enter from two requests at once
starting = threading.Lock()


class Hub:
    """Fan-out of events to all open browser tabs."""

    def __init__(self):
        self.socks, self.loop = set(), None

    def send(self, ev):
        if self.loop and self.socks:
            try:
                asyncio.run_coroutine_threadsafe(self._send(ev), self.loop)
            except RuntimeError:
                pass

    async def _send(self, ev):
        for s in list(self.socks):
            try:
                await asyncio.wait_for(s.send_json(ev), 2)
            except Exception:
                self.socks.discard(s)


hub = Hub()
mouse = Reader(hub.send)
parts = {}


class Job:
    def __init__(self, part, name, setup, cfg):
        stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
        while True:
            self.id = stamp if n == 1 else f"{stamp}-{n}"
            self.dir = JOBS / self.id
            try:
                self.dir.mkdir(parents=True)
                break
            except FileExistsError:
                n += 1
        self.part, self.name, self.cfg = part, name, cfg
        self.events, self.frames, self.state = [], [], "running"
        ctx = mp.get_context("spawn")
        self.q, self.stop = ctx.Queue(), ctx.Value("i", 0)
        self.proc = ctx.Process(target=worker_main, args=(str(PARTS / f"{part}.step"), setup, cfg, str(self.dir), self.q, self.stop), daemon=True)
        self.proc.start()
        threading.Thread(target=self._pump, daemon=True).start()

    def _push(self, ev):
        if ev["type"] == "frame":
            self.frames.append(ev["i"])
        else:
            self.events.append(ev)
        if ev["type"] in ("done", "error", "cancelled"):
            self.state = ev["type"]
            try:
                (self.dir / "job.json").write_text(json.dumps(self.snapshot()), encoding="utf-8")
            except OSError as e:
                print("Could not save the run summary:", e, flush=True)
        hub.send({**ev, "job": self.id})

    def _pump(self):
        while self.state == "running":
            try:
                self._push(self.q.get(timeout=0.5))
            except queue.Empty:
                if not self.proc.is_alive() and self.q.empty():
                    self._push(dict(type="cancelled") if self.stop.value == 2 else
                               dict(type="error", text=f"The solver process stopped unexpectedly (code {self.proc.exitcode}). It may have run out of memory; try a coarser mesh."))

    def cancel(self):
        self.stop.value = 2

        def kill():
            self.proc.join(4)
            if self.proc.is_alive():
                self.proc.terminate()
        threading.Thread(target=kill, daemon=True).start()

    def snapshot(self):
        return dict(id=self.id, part=self.part, name=self.name, cfg=self.cfg, state=self.state, events=self.events, frames=self.frames)


class PastJob:
    """A finished run read back from disk, so restarting the server does not lose it."""
    proc = None

    def __init__(self, d):
        self.__dict__.update(d)
        self.dir = JOBS / self.id

    snapshot = Job.snapshot


def last_job():
    for d in sorted(JOBS.iterdir(), reverse=True) if JOBS.exists() else []:
        try:
            return PastJob(json.loads((d / "job.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return None


job = None


@asynccontextmanager
async def life(app):
    global job
    hub.loop = asyncio.get_running_loop()
    job = last_job()
    mouse.start()
    yield
    if job and job.proc and job.proc.is_alive():
        job.proc.terminate()


app = FastAPI(lifespan=life)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)


@app.exception_handler(ValueError)
async def bad_value(req, e):
    return JSONResponse(dict(detail=str(e)), 400)


@app.exception_handler(KeyError)
async def bad_key(req, e):
    return JSONResponse(dict(detail=f"The request is missing {e}."), 400)


def get_part(pid):
    with compute:
        if pid not in parts:
            p = PARTS / f"{pid}.step"
            if not isinstance(pid, str) or not pid.isalnum() or not p.exists():
                raise HTTPException(404, "That part is no longer stored. Open the STEP file again.")
            new = Part(p)
            parts.clear()
            parts[pid] = new
        return parts[pid]


def vet(f):
    """Open a new file in its own process first, so a file that crashes the CAD kernel cannot take the server down."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pr = ctx.Process(target=check_step, args=(str(f), q), daemon=True)
    pr.start()
    end = time.time() + 180
    try:
        while time.time() < end:
            try:
                err = q.get(timeout=0.3)
                if err:
                    raise HTTPException(400, err)
                return
            except queue.Empty:
                if not pr.is_alive() and q.empty():
                    raise HTTPException(400, "This STEP file crashed the CAD reader. Export it again, or simplify it.") from None
        raise HTTPException(400, "This STEP file took over 3 minutes to read. Simplify it and try again.")
    finally:
        if pr.is_alive():
            pr.join(2)
            pr.kill()


def tidy_parts(keep):
    """Forget the oldest uploads, but never one a stored run still refers to."""
    used = {keep, job.part if job else None}
    old = sorted(PARTS.glob("*.step"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP_PARTS:]
    for p in old:
        if p.stem not in used:
            p.unlink(missing_ok=True)


def part_json(pid):
    p = get_part(pid)
    return dict(id=pid, bounds=p.bounds.tolist(), volume=p.volume, solids=p.n_solids, faces=p.faces)


def load_bytes(data):
    pid = hashlib.sha1(data).hexdigest()[:12]
    PARTS.mkdir(parents=True, exist_ok=True)
    f = PARTS / f"{pid}.step"
    if not f.exists():
        tmp = PARTS / f"{pid}-{threading.get_ident()}.tmp"
        try:
            tmp.write_bytes(data)
            vet(tmp)
            tmp.replace(f)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        os.utime(f)
    out = part_json(pid)
    tidy_parts(pid)
    return out


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"The file is over {MAX_UPLOAD // 1_000_000} MB.")
    return await run_in_threadpool(load_bytes, data)


@app.post("/api/sample")
def sample():
    return load_bytes((ROOT / "samples" / "wall_bracket.step").read_bytes())


@app.get("/api/part/{pid}")
def part_info(pid: str):
    return part_json(pid)


@app.get("/api/part/{pid}/mesh")
def part_mesh(pid: str):
    p = get_part(pid)
    return Response(pack({}, p.V.astype(np.float32), p.T.astype(np.uint32), p.tri_face.astype(np.uint32), p.edges.astype(np.float32)),
                    media_type="application/octet-stream")


@app.post("/api/premesh")
def premesh(body: dict = Body(...)):
    """Voxel mesh with everything the solver will see. Works before the setup is complete."""
    with compute:
        return _premesh(get_part(body["part"]), body["setup"], body["cfg"])


def _premesh(p, setup, cfg):
    optimize.validate(p, setup, cfg, complete=False)
    try:
        grid = optimize.make_grid(p, cfg, voxel.planes(setup))
        if not grid.mask.any():
            raise ValueError("Nothing left at this resolution. Use a finer mesh.")
        cls = np.zeros(grid.shape, np.uint8)
        for k, key in ((3, "keeps"), (2, "loads"), (1, "fixtures")):
            for it in setup.get(key, []):
                if it["faces"]:
                    cls[voxel.skin(grid, p, it["faces"], float(it.get("keep", 2)))] = k
        cls[voxel.mirrored(cls > 0, grid.sym) & grid.mask & (cls == 0)] = 3
        locked = cls > 0
        if cfg["mode"] == "extrude":
            locked = locked.any(optimize.AX[cfg["axis"]], keepdims=True) & grid.mask
        note, nodes, totals = None, np.zeros((0, 3)), []
        fx = [f for f in setup["fixtures"] if f["faces"]]
        ld = [f for f in setup["loads"] if f["faces"]]
        try:
            bc = voxel.BC(grid, grid.mask, p, fx, ld)
            nodes = np.unique(np.concatenate(bc.fix_nodes), axis=0) if bc.fix_nodes else nodes
            totals = bc.totals
            if fx:
                bc.check()
            else:
                note = "No fixtures yet."
        except ValueError as e:
            note = str(e)
        Q, C = voxel.quads(grid.mask, cls)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    vv = float(grid.mask.sum() * grid.h ** 3)
    meta = dict(h=grid.h, voxels=int(grid.mask.sum()), grid=grid.shape, volume_error=vv / p.volume - 1, note=note,
                totals=totals, locked=float(locked.sum() / grid.mask.sum()), feature=optimize.min_feature(cfg["printer"]))
    return Response(pack(meta, (grid.origin + Q.reshape(-1, 3) * grid.h).astype(np.float32), C.astype(np.uint32),
                         (grid.origin + nodes * grid.h).astype(np.float32)), media_type="application/octet-stream")


@app.post("/api/symmetry")
def symmetry(body: dict = Body(...)):
    """How much of the part has a mirror image across each plane."""
    out = {}
    with compute:
        p = get_part(body["part"])
        for ax, pos in voxel.planes(body).items():
            if not p.bounds[0][ax] - 1e-6 <= pos <= p.bounds[1][ax] + 1e-6:
                raise HTTPException(400, "That symmetry plane is outside the part.")
            g = voxel.Grid(p, voxel.RES["draft"], {ax: pos})
            out["xyz"[ax]] = float((g.mask & voxel.flip(g.mask, ax, g.sym[ax], False)).sum() / max(1, g.mask.sum()))
    return out


@app.post("/api/run")
def start(body: dict = Body(...)):
    global job
    optimize.validate(get_part(body["part"]), body["setup"], body["cfg"])
    with starting:
        if job and job.state == "running":
            raise HTTPException(409, "A run is already in progress.")
        JOBS.mkdir(parents=True, exist_ok=True)
        for old in sorted(JOBS.iterdir())[:-(KEEP_JOBS - 1)]:
            shutil.rmtree(old, ignore_errors=True)
        job = Job(body["part"], str(body.get("name", "part"))[:200], body["setup"], body["cfg"])
        return job.snapshot()


@app.post("/api/stop")
def stop(body: dict = Body(...)):
    if job and job.state == "running":
        if body.get("finish"):
            job.stop.value = 1
        else:
            job.cancel()
    return {}


@app.get("/api/job")
def current():
    return job.snapshot() if job else {}


@app.get("/api/job/{jid}/frame/{i}")
def get_frame(jid: str, i: int):
    f = JOBS / jid / "frames" / f"{i}.bin"
    if not jid.replace("-", "").isdigit() or not f.exists():
        raise HTTPException(404, "Step not found.")
    return FileResponse(f, media_type="application/octet-stream", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/job/{jid}/export/{kind}")
def export(jid: str, kind: str):
    files = {"step": "result.step", "stl": "result.stl", "stl_bed": "result_bed.stl"}
    f = JOBS / jid / files.get(kind, "none")
    if not jid.replace("-", "").isdigit() or not f.exists():
        raise HTTPException(404, "That file was not produced.")
    stem = Path(job.name).stem if job and job.id == jid else "part"
    return FileResponse(f, filename=f"{stem}_optimized{'_print' if kind == 'stl_bed' else ''}{f.suffix}")


@app.post("/api/meshplan")
def meshplan(body: dict):
    with compute:
        p = get_part(body["part"])
        optimize.validate(p, dict(fixtures=[], loads=[]), body["cfg"], complete=False)
        return optimize.mesh_plan(p, body["cfg"])


@app.get("/api/system")
def system():
    gpu = None
    try:
        import warp as wp

        from . import fea_gpu
        if fea_gpu.available():
            gpu = wp.get_device("cuda:0").name
    except ImportError:
        pass   # CPU-only install
    except Exception as e:
        print("GPU check failed:", e, flush=True)
    return dict(gpu=gpu, threads=os.cpu_count(), mouse=mouse.status)


def foreign(headers):
    """True for a request sent by a page on another website. A proxy in front may change Host, so its names are accepted too."""
    origin = headers.get("origin", "").split("://")[-1]
    return bool(origin) and origin != headers.get("host") and origin.rsplit(":", 1)[0] not in extra_hosts


@app.websocket("/ws")
async def ws(s: WebSocket):
    if foreign(s.headers):
        await s.close()
        return
    await s.accept()
    hub.socks.add(s)
    await s.send_json(mouse.status)
    try:
        while True:
            await s.receive_text()
    except WebSocketDisconnect:
        hub.socks.discard(s)


@app.middleware("http")
async def fresh(req, call_next):
    if req.method == "POST":
        if foreign(req.headers):
            return JSONResponse(dict(detail="Requests from other websites are not accepted."), 403)
        size, limit = req.headers.get("content-length", ""), MAX_UPLOAD + 10_000 if req.url.path == "/api/upload" else MAX_BODY
        if not size.isdigit():
            return JSONResponse(dict(detail="The request has no length."), 411)
        if int(size) > limit:
            return JSONResponse(dict(detail=f"The file is over {limit // 1_000_000} MB."), 413)
    r = await call_next(req)
    if not req.url.path.startswith("/api/job/"):
        r.headers["Cache-Control"] = "no-cache"
    return r


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; there is no login, so think before opening this up")
    ap.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                    help="extra hostname to answer to, for example the name of an HTTPS proxy in front (repeatable)")
    a = ap.parse_args()
    hosts.extend(a.allow_host)
    extra_hosts.extend(a.allow_host)
    url = f"http://localhost:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"\n  Tendril is running at {url}\n  Press Ctrl+C to quit.\n", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
