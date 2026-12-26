"""Runs one optimisation in its own process so the UI stays responsive and a run can be killed."""
import json
import os
import traceback
from pathlib import Path


def pack(meta, *arrays):
    """uint32 header length, JSON header (4-byte aligned), then raw little-endian arrays."""
    specs = []
    for a in arrays:
        specs.append([a.dtype.str[1:], a.size])
    h = json.dumps({**meta, "arrays": specs}).encode()
    h += b" " * (-len(h) % 4)
    return len(h).to_bytes(4, "little") + h + b"".join(a.tobytes() for a in arrays)


def be_polite():
    """Below-normal priority: use idle cores without making the desktop or a game stutter."""
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
        else:
            os.nice(5)
    except Exception:
        pass


def check_step(path, q):
    """Reads an uploaded file in a throwaway process: a broken STEP can crash the CAD kernel outright."""
    try:
        from .geometry import Part
        Part(path)
        q.put(None)
    except Exception as e:
        q.put(str(e) or type(e).__name__)


def main(step, setup, cfg, outdir, q, stop):
    be_polite()
    try:
        # numba is already loaded by now, so environment variables would come too late
        import numba
        threads = int(cfg.get("threads") or 0)
        if threads:
            numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
        import numpy as np
        from . import optimize
        from .geometry import Part
        out = Path(outdir)
        (out / "frames").mkdir(parents=True, exist_ok=True)

        def frame(i, V, T, util):
            data = pack(dict(i=i), np.asarray(V, np.float32), np.asarray(T, np.uint32), np.asarray(util, np.float32))
            tmp = out / "frames" / f"{i}.tmp"
            tmp.write_bytes(data)
            tmp.replace(out / "frames" / f"{i}.bin")
            q.put(dict(type="frame", i=i))

        optimize.run(Part(step), setup, cfg, q.put, frame, lambda: stop.value, out)
    except Exception as e:
        if type(e).__name__ == "Cancelled":
            q.put(dict(type="cancelled"))
        else:
            traceback.print_exc()
            q.put(dict(type="error", text=str(e) or type(e).__name__))
