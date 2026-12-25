"""Local web server: serves the UI, holds the current part and job, relays live events."""
import argparse
import asyncio
import hashlib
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
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import optimize, voxel
from .geometry import Part
from .spacemouse import Reader
from .worker import main as worker_main, pack

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PARTS, JOBS = DATA / "parts", DATA / "jobs"
KEEP_JOBS = 5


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
        self.id = time.strftime("%Y%m%d-%H%M%S")
        self.dir = JOBS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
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


job = None


@asynccontextmanager
async def life(app):
    hub.loop = asyncio.get_running_loop()
    mouse.start()
    yield
    if job and job.proc.is_alive():
        job.proc.terminate()


app = FastAPI(lifespan=life)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def get_part(pid):
    if pid not in parts:
        p = PARTS / f"{pid}.step"
        if not pid.isalnum() or not p.exists():
            raise HTTPException(404, "That part is no longer stored. Open the STEP file again.")
        parts.clear()
        parts[pid] = Part(p)
    return parts[pid]


def part_json(pid):
    p = get_part(pid)
    return dict(id=pid, bounds=p.bounds.tolist(), volume=p.volume, solids=p.n_solids, faces=p.faces)


def load_bytes(data):
    pid = hashlib.sha1(data).hexdigest()[:12]
    PARTS.mkdir(parents=True, exist_ok=True)
    f = PARTS / f"{pid}.step"
    if not f.exists():
        f.write_bytes(data)
    try:
        return part_json(pid)
    except HTTPException:
        raise
    except Exception as e:
        f.unlink(missing_ok=True)
        raise HTTPException(400, str(e))


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    return await run_in_threadpool(load_bytes, await file.read())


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
    p, setup, cfg = get_part(body["part"]), body["setup"], body["cfg"]
    try:
        grid = voxel.Grid(p, voxel.RES[cfg["resolution"]], voxel.planes(setup))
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
        raise HTTPException(400, str(e))
    vv = float(grid.mask.sum() * grid.h ** 3)
    meta = dict(h=grid.h, voxels=int(grid.mask.sum()), grid=grid.shape, volume_error=vv / p.volume - 1, note=note,
                totals=totals, locked=float(locked.sum() / grid.mask.sum()), feature=optimize.min_feature(cfg["printer"]))
    return Response(pack(meta, (grid.origin + Q.reshape(-1, 3) * grid.h).astype(np.float32), C.astype(np.uint32),
                         (grid.origin + nodes * grid.h).astype(np.float32)), media_type="application/octet-stream")


@app.post("/api/symmetry")
def symmetry(body: dict = Body(...)):
    """How much of the part has a mirror image across each plane."""
    p, out = get_part(body["part"]), {}
    for ax, pos in voxel.planes(body).items():
        g = voxel.Grid(p, voxel.RES["draft"], {ax: pos})
        out["xyz"[ax]] = float((g.mask & voxel.flip(g.mask, ax, g.sym[ax], False)).sum() / max(1, g.mask.sum()))
    return out


@app.post("/api/run")
def start(body: dict = Body(...)):
    global job
    if job and job.state == "running":
        raise HTTPException(409, "A run is already in progress.")
    get_part(body["part"])
    JOBS.mkdir(parents=True, exist_ok=True)
    for old in sorted(JOBS.iterdir())[:-(KEEP_JOBS - 1)]:
        shutil.rmtree(old, ignore_errors=True)
    job = Job(body["part"], body.get("name", "part"), body["setup"], body["cfg"])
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


@app.get("/api/system")
def system():
    gpu = None
    try:
        import warp as wp
        from . import fea_gpu
        if fea_gpu.available():
            gpu = wp.get_device("cuda:0").name
    except Exception:
        pass
    return dict(gpu=gpu, threads=os.cpu_count(), mouse=mouse.status)


@app.websocket("/ws")
async def ws(s: WebSocket):
    origin = s.headers.get("origin", "")
    if origin and origin.split("://")[-1] != s.headers.get("host"):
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
    r = await call_next(req)
    if not req.url.path.startswith("/api/job/"):
        r.headers["Cache-Control"] = "no-cache"
    return r


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://localhost:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"\n  Tendril is running at {url}\n  Press Ctrl+C to quit.\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
