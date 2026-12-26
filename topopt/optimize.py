"""Topology optimisation loop.

Density method (SIMP) with a smoothing filter, a sharpening projection, an
optional 45-degree self-support filter and either free-form or extruded
variables. The objective mixes stiffness with an aggregated layer-aware stress;
the material budget is either fixed or steered so the part just reaches the
requested safety factor. The exported shape is always re-analysed at the end.
"""
import math
import time
import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from . import geometry
from .fea import Solver, quad
from .voxel import BC, Grid, RES, connected, mirrored, planes, skin, voxelize

EMIN = 1e-6
PN = 10          # stress aggregation exponent
PCT = 99.8       # "peak" stress = this percentile by volume; ignores isolated voxel-corner spikes
ERODE = 0.6      # projection threshold used for analysis; geometry uses 0.5
AX = {"x": 0, "y": 1, "z": 2}
ITERS = {"draft": 45, "standard": 60, "fine": 75, "ultra": 90}


class Cancelled(Exception):
    pass


# ------------------------------------------------------------- overhang filter
P_, EPS = 40.0, 1e-4
Q_ = P_ + math.log(5) / math.log(0.5)
SUP = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


@njit(cache=True, parallel=True)
def _am_forward(b, dom, out):
    """Printed density: a voxel can only exist if one of the 5 voxels below it does."""
    L, nx, ny = b.shape
    out[0] = b[0]
    for l in range(1, L):
        for i in prange(nx):
            for j in range(ny):
                if not dom[l, i, j]:
                    continue
                s, any_ = 0.0, False
                for di, dj in SUP:
                    a, c = i + di, j + dj
                    if 0 <= a < nx and 0 <= c < ny and dom[l - 1, a, c]:
                        any_ = True
                        s += out[l - 1, a, c] ** P_
                if not any_:
                    out[l, i, j] = b[l, i, j]  # part itself starts here: nothing to redesign
                else:
                    X = (s + 1e-30) ** (1 / Q_)
                    d = b[l, i, j] - X
                    out[l, i, j] = max(0.0, 0.5 * (b[l, i, j] + X - math.sqrt(d * d + EPS) + math.sqrt(EPS)))


@njit(cache=True)
def _am_adjoint(b, dom, out, g):
    """Turns dF/d(printed) in g into dF/d(blueprint), top layer first."""
    L, nx, ny = b.shape
    for l in range(L - 1, 0, -1):
        for i in range(nx):
            for j in range(ny):
                if not dom[l, i, j]:
                    continue
                s, any_ = 0.0, False
                for di, dj in SUP:
                    a, c = i + di, j + dj
                    if 0 <= a < nx and 0 <= c < ny and dom[l - 1, a, c]:
                        any_ = True
                        s += out[l - 1, a, c] ** P_
                if not any_:
                    continue
                X = (s + 1e-30) ** (1 / Q_)
                d = b[l, i, j] - X
                r = d / math.sqrt(d * d + EPS)
                lam = g[l, i, j]
                g[l, i, j] = lam * 0.5 * (1 - r)
                k = lam * 0.5 * (1 + r) * (P_ / Q_) * X / (s + 1e-30)
                for di, dj in SUP:
                    a, c = i + di, j + dj
                    if 0 <= a < nx and 0 <= c < ny and dom[l - 1, a, c]:
                        g[l - 1, a, c] += k * out[l - 1, a, c] ** (P_ - 1)


class Fields:
    """design variables x -> physical density rho, and the chain rule back."""

    def __init__(self, mask, passive, radius_vox, extrude, build, overhang, sym=None):
        self.mask, self.passive, self.ex = mask, passive, extrude
        self.sig = max(radius_vox, 1.2) / 2.4
        self.norm = self._g(mask.astype(np.float32))
        self.build, self.am = build, overhang
        if extrude is not None:
            self.count = np.maximum(mask.sum(extrude, keepdims=True), 1)
        self.orbit = None
        if sym:  # voxels that are mirror images of each other share one label, hence one density
            ix = [np.arange(s) for s in mask.shape]
            for ax, c in sym.items():
                ix[ax] = np.where((c - ix[ax] >= 0) & (c - ix[ax] < mask.shape[ax]), np.minimum(ix[ax], c - ix[ax]), ix[ax])
            lab = np.ravel_multi_index(np.meshgrid(*ix, indexing="ij"), mask.shape)[mask]
            self.orbit = np.unique(lab, return_inverse=True)[1]
            self.osize = np.bincount(self.orbit)

    def _sym(self, a):
        """Average over mirror images. A symmetric operator, so it is its own adjoint."""
        if self.orbit is not None:
            a = a.copy()
            a[self.mask] = (np.bincount(self.orbit, a[self.mask]) / self.osize)[self.orbit]
        return a

    def _g(self, a):
        for ax in range(3):
            if ax != self.ex:
                a = gaussian_filter1d(a, self.sig, axis=ax, mode="constant", truncate=3)
        return a

    def _orient(self, a):
        ax, up = self.build
        a = np.moveaxis(a, ax, 0)
        return a if up else a[::-1]

    def forward(self, x, beta, eta=ERODE):
        """eta > 0.5 gives a slightly thinned shape. Analysing that one while exporting the 0.5 shape
        stops the optimiser from relying on hairline connections that would not print."""
        self.beta, self.eta = beta, eta
        full = np.zeros(self.mask.shape, np.float32)
        full[self.mask] = x
        if self.ex is not None:
            full = np.where(self.mask, full.sum(self.ex, keepdims=True) / self.count, 0).astype(np.float32)
        t = np.where(self.mask, self._g(full) / np.maximum(self.norm, 1e-6), 0)
        t = self._sym(t)
        self.t = t
        k = math.tanh(beta * eta)
        r = (k + np.tanh(beta * (t - eta))) / (k + math.tanh(beta * (1 - eta)))
        r[self.passive] = 1
        r[~self.mask] = 0
        if self.am:
            self.b = np.ascontiguousarray(self._orient(r)).astype(np.float64)
            self.dom = np.ascontiguousarray(self._orient(self.mask))
            self.pr = np.zeros_like(self.b)
            _am_forward(self.b, self.dom, self.pr)
            q = np.zeros_like(r)
            self._orient(q)[...] = self.pr
            q[self.passive] = 1
            r = q
        return np.clip(r[self.mask], 0, 1).astype(np.float64)

    def backward(self, g):
        full = np.zeros(self.mask.shape, np.float64)
        full[self.mask] = g
        full[self.passive] = 0
        if self.am:
            G = np.ascontiguousarray(self._orient(full)).copy()
            _am_adjoint(self.b, self.dom, self.pr, G)
            self._orient(full)[...] = G
            full[self.passive] = 0
        k = math.tanh(self.beta * self.eta) + math.tanh(self.beta * (1 - self.eta))
        full *= self.beta * (1 - np.tanh(self.beta * (self.t - self.eta)) ** 2) / k
        full = self._sym(full)
        full = np.where(self.mask, self._g((full / np.maximum(self.norm, 1e-6)).astype(np.float32)), 0)
        if self.ex is not None:
            full = np.where(self.mask, full.sum(self.ex, keepdims=True) / self.count, 0)
        return full[self.mask].astype(np.float64)


class MMA:
    """Method of moving asymptotes, one linear volume constraint."""

    def __init__(self, n):
        self.x1 = self.x2 = None
        self.s = np.full(n, 0.3)

    def step(self, x, dj, dv, need, move):
        """Minimise dj.x subject to dv.(xnew-x) = need (bisection on the multiplier)."""
        if self.x2 is not None:
            z = (x - self.x1) * (self.x1 - self.x2)
            self.s = np.clip(self.s * np.where(z > 0, 1.15, np.where(z < 0, 0.7, 1.0)), 0.02, 0.6)
        s = self.s
        lo = np.maximum(np.maximum(0, x - move), x - 0.9 * s)
        hi = np.minimum(np.minimum(1, x + move), x + 0.9 * s)
        sc = 1 / max(np.abs(dj).mean(), 1e-30)
        vs = 1 / max(dv.mean(), 1e-30)
        p0 = s * s * (np.maximum(dj, 0) * sc * 1.001 + 0.001 * np.abs(dj) * sc + 1e-4)
        q0 = s * s * (np.maximum(-dj, 0) * sc * 1.001 + 0.001 * np.abs(dj) * sc + 1e-4)
        V = s * s * dv * vs

        def cand(lam):
            a = np.sqrt(p0 + max(lam, 0) * V)
            b = np.sqrt(q0 + max(-lam, 0) * V)
            return np.clip(x + s * (b - a) / (a + b), lo, hi)

        l1, l2 = -1e6, 1e6
        for _ in range(60):
            m = (l1 + l2) / 2 if abs(l1) < 1e-3 or abs(l2) < 1e-3 or l1 * l2 < 0 else math.copysign(math.sqrt(l1 * l2), l1)
            if dv @ (cand(m) - x) > need:
                l1 = m
            else:
                l2 = m
            if l2 - l1 < 1e-6 * (abs(l1) + abs(l2)) + 1e-12:
                break
        new = cand(l2)
        self.x2, self.x1 = self.x1, x.copy()
        return new


def stress_form(D, mat, axis):
    """Quadratic form V: s'Vs = (equivalent stress)^2, scaled so weak layer bonding counts as higher stress."""
    V = np.zeros((6, 6))
    V[:3, :3] = -0.5
    V[[0, 1, 2], [0, 1, 2]] = 1
    V[[3, 4, 5], [3, 4, 5]] = 3
    a = max(0.0, (mat["sxy"] / mat["sz"]) ** 2 - 1)
    V[axis, axis] += a
    for k, pair in enumerate(((0, 1), (1, 2), (2, 0))):
        if axis in pair:
            V[3 + k, 3 + k] += 3 * a
    return D @ V @ D


def stress_term(S, rho, s2, U, A, form, unit, KE, ref, tol=5e-3):
    """Aggregated utilisation over all voxels and load cases, with its gradient by the adjoint method."""
    n = len(rho)
    agg = sum(((np.sqrt(rho) * s / ref) ** PN).sum() for s in s2.values()) / n
    dS = np.zeros(n)
    for c, s in s2.items():
        w = (np.sqrt(rho) * s / ref) ** (PN - 1) * agg ** (1 / PN - 1) / n / ref
        dS += w * 0.5 * s / np.sqrt(np.maximum(rho, 1e-3))
        g = w * np.sqrt(rho) / s * unit ** 2
        ue = (U[c][S.conn].reshape(n, 24) @ form * g[:, None]).reshape(n, 8, 3)
        rhs = np.stack([np.bincount(S.conn.ravel(), ue[:, :, d].ravel(), S.n) for d in range(3)], 1)
        A[c] = S.solve(-rhs, A.get(c), tol=tol)
        dS += 3 * rho ** 2 * quad(KE, S.conn, A[c], U[c])
    return agg ** (1 / PN), dS


def gpu_fits(n):
    """Room for n voxels: about 1.2 kB each plus working space. A game running can leave less than that."""
    from . import fea_gpu
    return fea_gpu.free_bytes() >= 1200 * n + 1.5e9


def find_device(device, n):
    """Where a run of n voxels would go: gpu, cpu, or cpu_busy when the card is short of free memory."""
    if device != "cpu":
        try:
            from . import fea_gpu
            if fea_gpu.available():
                return "gpu" if device == "gpu" or gpu_fits(n) else "cpu_busy"
        except ImportError:
            pass   # the GPU solver is not installed here
        except Exception as e:
            print("GPU check failed, using CPU:", e, flush=True)
    return "cpu"


ACROSS = {"gpu": 3, "cpu": 2}   # voxels across the thinnest member
LEAST = {"gpu": RES["standard"], "cpu": RES["draft"]}   # small or chunky parts still need enough voxels for the stresses
BOX = 20_000_000   # bounding-box cells, leaving room for the finer checking mesh


def mesh_plan(part, cfg):
    """Voxel size for this run. "auto" follows the minimum thickness and the hardware; the others are fixed counts."""
    feat, res, dev = min_feature(cfg["printer"]), cfg["resolution"], cfg.get("device", "auto")
    box = float(np.prod(part.bounds[1] - part.bounds[0]))

    def size(across, least):
        want = min(feat / across, (part.volume / least) ** (1 / 3))
        return max(want, (part.volume / RES["ultra"]) ** (1 / 3), (box / BOX) ** (1 / 3))

    if res != "auto":
        h = (part.volume / RES[res]) ** (1 / 3)
        use = find_device(dev, part.volume / h ** 3)
    else:
        for across in (ACROSS["gpu"], ACROSS["cpu"]):   # a nearly full card may still take the coarser mesh
            h = size(across, LEAST["gpu"] if across == ACROSS["gpu"] else LEAST["cpu"])
            use = find_device(dev, part.volume / h ** 3)
            if use == "gpu":
                break
    return dict(h=h, voxels=round(part.volume / h ** 3), feature=feat, thinnest=max(feat, 2 * h), device=use,
                coarse=2 * h > feat * 1.02, auto=res == "auto")


def make_grid(part, cfg, sym=None):
    if cfg["resolution"] == "auto":
        return Grid(part, None, sym, hmax=mesh_plan(part, cfg)["h"])
    return Grid(part, RES[cfg["resolution"]], sym)


def make_solver(mask, h, nu, fixed, device):
    if device != "cpu":
        try:
            from . import fea_gpu
            if fea_gpu.available():
                if device == "auto" and not gpu_fits(mask.sum()):
                    return Solver(mask, h, nu, fixed), "cpu_busy"
                return fea_gpu.GpuSolver(mask, h, nu, fixed), "gpu"
            if device == "gpu":
                raise ValueError("No usable NVIDIA GPU here. Set the solver to Auto or CPU.")
        except ImportError:
            if device == "gpu":
                raise ValueError("The GPU solver is not installed here. Set the solver to Auto or CPU.") from None
        except Exception as e:
            if device == "gpu":
                raise
            print("GPU solver unavailable, using CPU:", e, flush=True)
    return Solver(mask, h, nu, fixed), "cpu"


def min_feature(pr):
    """Thinnest member worth printing: all perimeters on both sides, no infill gap."""
    return pr.get("min_feature") or max(2 * pr["walls"] * 1.05 * pr["nozzle"], 4 * pr["nozzle"])


def validate(part, setup, cfg, complete=True):
    """Readable errors for bad input. complete=False allows a setup that is still being filled in."""
    def num(v, name, lo=None, hi=1e9, strict=True):
        v = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan
        if abs(v) > 1e9:
            v = math.nan
        if not math.isfinite(v) or (lo is not None and (v <= lo if strict else v < lo)) or (hi is not None and v > hi):
            lim = "" if lo is None else f" It must be {'above' if strict else 'at least'} {lo:g}" + (f" and at most {hi:g}." if hi is not None else ".")
            raise ValueError(f"{name} is not valid.{lim}")
        return v

    def pick(v, allowed, name):
        if v not in allowed:
            raise ValueError(f"{name} is not valid.")

    try:
        pr, mat = cfg["printer"], cfg["printer"]["material"]
        pick(cfg["resolution"], ("auto", *RES), "Mesh size")
        pick(cfg["mode"], ("free", "extrude"), "Geometry mode")
        pick(cfg["axis"], AX, "Extrusion axis")
        pick(cfg["goal"], ("weight", "strength", "combined"), "Goal")
        pick(cfg.get("device", "auto"), ("auto", "gpu", "cpu"), "Solver device")
        pick(pr["build"], [s + a for s in "+-" for a in "xyz"], "Build direction")
        num(cfg["sf"], "Safety factor", 0)
        num(cfg["mass_limit"], "Weight limit", 0, 1)
        num(cfg.get("balance", 0.5), "Balance", 0, 1, False)
        num(cfg.get("threads") or 0, "CPU workers", 0, 1024, False)
        num(mat["E"], "Stiffness", 0)
        num(mat["nu"], "Poisson's ratio", 0, 0.49)
        num(mat["sxy"], "Strength in layer", 0)
        num(mat["sz"], "Strength between layers", 0)
        num(mat["rho"], "Density", 0)
        num(pr["nozzle"], "Nozzle size", 0, 2)
        bool(pr["supports"])
        num(pr["walls"], "Wall loops", 1, 100, False)
        num(pr["infill"], "Infill", 0, 100)
        if pr.get("min_feature") is not None:
            num(pr["min_feature"], "Minimum thickness", 0, 1000)
        for ax, pos in (setup.get("symmetry") or {}).items():
            pick(ax, AX, "Symmetry axis")
            if pos is not None:
                num(pos, "Symmetry plane position", part.bounds[0][AX[ax]] - 1e-6, part.bounds[1][AX[ax]] + 1e-6)
        for kind in ("fixtures", "loads", "keeps"):
            if not isinstance(setup.get(kind, []), list):
                raise ValueError(f"The list of {kind} is not valid.")
            for it in setup.get(kind, []):
                if any(not isinstance(f, int) or not 0 <= f < len(part.faces) for f in it["faces"]):
                    raise ValueError(f"'{it['name']}' uses a face that is not in this part.")
                if complete and not it["faces"]:
                    raise ValueError(f"'{it['name']}' has no faces.")
                num(it.get("keep", 2), f"Keep solid depth of '{it['name']}'", 0, 1e4, False)
        for it in setup["fixtures"]:
            if len(it["lock"]) != 3:
                raise ValueError(f"Fixture '{it['name']}' is not valid.")
        for it in setup["loads"]:
            pick(it["type"], ("force", "pressure", "torque"), f"Type of load '{it['name']}'")
            if num(it["value"], f"Load '{it['name']}'") == 0:
                raise ValueError(f"Load '{it['name']}' is zero. Give it a value or delete it.")
            int(it.get("case", 1))
            if it.get("origin") is not None:
                if len(it["origin"]) != 3:
                    raise ValueError(f"Centre of load '{it['name']}' is not valid.")
                for v in it["origin"]:
                    num(v, f"Centre of load '{it['name']}'")
            if it["type"] != "pressure":
                d = [num(v, f"Direction of load '{it['name']}'") for v in it["direction"]]
                if len(d) != 3 or math.hypot(*d) < 1e-9:
                    raise ValueError(f"Load '{it['name']}' has no direction.")
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"The request is incomplete or malformed ({type(e).__name__}: {e}).") from e


def prepare(part, setup, cfg):
    """Shared by the pre-mesh preview and the optimiser."""
    if not setup["fixtures"]:
        raise ValueError("Add at least one fixture on the Setup page.")
    if not setup["loads"]:
        raise ValueError("Add at least one load on the Setup page.")
    grid = make_grid(part, cfg, planes(setup))
    bc = BC(grid, grid.mask, part, setup["fixtures"], setup["loads"])
    bc.check()
    passive = np.zeros(grid.shape, bool)
    for it in setup["fixtures"] + setup["loads"] + setup.get("keeps", []):
        if it["faces"]:
            passive |= skin(grid, part, it["faces"], float(it.get("keep", 2)))
    passive = mirrored(passive, grid.sym) & grid.mask
    if cfg["mode"] == "extrude":
        ax = AX[cfg["axis"]]
        passive = passive.any(ax, keepdims=True) & grid.mask
    return grid, bc, passive


def analyse(grid, mask, part, setup, mat, build_axis, device, rel=None, u0=None, tol=1e-6):
    """Solid FEA of a voxel shape. Returns peak utilisation (stress / strength), per-voxel field, deflection."""
    bc = BC(grid, mask, part, setup["fixtures"], setup["loads"])
    S, _ = make_solver(mask, grid.h, mat["nu"], bc.fixed, device)
    S.set_E(mat["E"] * (np.ones(len(S.conn)) if rel is None else rel))
    form = stress_form(S.D, mat, build_axis)
    util, disp = np.zeros(len(S.conn)), 0.0
    for c in bc.cases:
        u = S.solve(bc.force(c, S.nodes), tol=tol, maxit=600)
        if S.res > 1e-2 or not np.isfinite(u).all():
            raise RuntimeError("The stress check did not converge; the shape may be disconnected.")
        for B in S.Bg:
            util = np.maximum(util, quad(B.T @ form @ B, S.conn, u, u))
        disp = max(disp, float(np.linalg.norm(u, axis=1).max()))
    util = np.sqrt(util) * mat["E"] / grid.h / mat["sxy"]
    full = np.zeros(grid.shape, np.float32)
    full[mask] = util
    return dict(peak=float(np.percentile(util, PCT)), max=float(util.max()), field=full, disp=disp)


def infill_rel(grid, mask, pr):
    """Stiffness and mass factors per voxel: perimeters are solid, the core is infill."""
    if pr["infill"] >= 100:
        n = int(mask.sum())
        return np.ones(n), np.ones(n)
    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1, 1:-1][mask] * grid.h - grid.h / 2
    core = d > pr["walls"] * 1.05 * pr["nozzle"]
    f = max(pr["infill"], 5) / 100
    return np.where(core, f ** 1.5, 1.0), np.where(core, f, 1.0)


def run(part, setup, cfg, emit, frame, stopped, outdir):
    """emit(dict) sends progress; frame(i, V, T, util) stores one step's geometry; stopped() -> 0/1(finish now)/2(cancel)."""
    t0 = time.time()
    validate(part, setup, cfg)
    pr, mat = cfg["printer"], cfg["printer"]["material"]
    build = (AX[pr["build"][1]], pr["build"][0] == "+")
    emit(dict(type="stage", text="Building voxel mesh"))
    grid, bc, passive = prepare(part, setup, cfg)
    mask, h = grid.mask, grid.h
    fixed_seed = np.zeros(grid.shape, bool)
    for it in setup["fixtures"]:
        fixed_seed |= skin(grid, part, it["faces"], h)
    good = connected(mask, fixed_seed)
    if good.sum() < 0.98 * mask.sum():
        raise ValueError("Part of the model is not connected to any fixture. Thin walls may be lost: use a finer mesh.")
    grid.mask = mask = good
    passive &= mask
    n = int(mask.sum())
    pf = passive.sum() / n
    if pf > 0.9:
        raise ValueError("Fixtures, loads and kept faces already lock over 90% of the part, so there is nothing to optimise. "
                         "Reduce the keep depth" + (" or pick another extrude axis." if cfg["mode"] == "extrude" else "."))
    ex = AX[cfg["axis"]] if cfg["mode"] == "extrude" else None
    feat = max(min_feature(pr), 2 * h)
    if feat > 1.02 * min_feature(pr):
        emit(dict(type="warn", text=f"The mesh is too coarse for your {min_feature(pr):.2f} mm minimum thickness, so members will be about {feat:.1f} mm or thicker. "
                  + ("The part is too large for a finer Auto mesh." if cfg["resolution"] == "auto" else "Set the mesh to Auto to match it.")))
    overhang = ex is None and not pr["supports"]
    if overhang and build[0] in grid.sym:
        overhang = False
        emit(dict(type="warn", text="Symmetry across the build direction rules out support-free printing, so the 45° overhang limit is off for this run."))
    F = Fields(mask, passive, feat / h, ex, build, overhang, grid.sym)
    emit(dict(type="stage", text="Preparing solver (the first run on a machine compiles it, which takes a minute or two)"))
    S, dev = make_solver(mask, h, mat["nu"], bc.fixed, cfg.get("device", "auto"))
    emit(dict(type="info", voxels=n, h=h, device=dev, feature=feat, dofs=3 * S.n, passive=float(pf)))
    cases = {c: bc.force(c, S.nodes) for c in bc.cases}
    for c, f in cases.items():
        if np.abs(f * S.free).max() < 1e-9:
            raise ValueError(f"The loads in case {c} act only on points that are held by a fixture, so they do nothing.")
    B0 = S.Bc
    form = B0.T @ stress_form(S.D, mat, build[0]) @ B0
    unit = mat["E"] / h / mat["sxy"]
    KE = S.KE * mat["E"]

    # the limit is a share of the CAD volume; voxels over- or undershoot it slightly
    goal, cap, sf = cfg["goal"], min(1.0, float(cfg["mass_limit"]) * part.volume / (n * h ** 3)), float(cfg["sf"])
    bal = {"weight": 0.0, "strength": 1.0}.get(goal, float(cfg.get("balance", 0.5)))
    floor = min(0.98, pf + 0.04)
    top = 1.0 if goal == "weight" else max(cap, floor)
    if goal != "weight" and cap < floor:
        emit(dict(type="warn", text=f"Kept faces and the least material around them need about {floor:.0%} of the weight, so the {cap:.0%} limit cannot be met."))
    vol = top if goal == "strength" else min(top, max(floor, 0.6))
    gamma = cfg.get("stress_weight", 0.8 if goal == "strength" else 0.6)   # weight of stress vs stiffness
    x = np.full(n, min(vol, 0.95))
    opt = MMA(n)
    U, A = {}, {}
    C0 = None
    calib = 1.0
    N = ITERS[cfg["resolution"] if cfg["resolution"] in RES else min(RES, key=lambda r: abs(math.log(n / RES[r])))]
    hist, it, best, rounds, vmin = [], 0, None, 0, 0.0
    phase_end, beta_max = N, 16.0

    def ensure():
        if stopped() == 2:
            raise Cancelled

    while True:
        it += 1
        ensure()
        ti = time.time()
        k = it / N
        beta = 1.0 if k < 0.25 else 2.0 if k < 0.45 else 4.0 if k < 0.62 else 8.0 if k < 0.8 else beta_max
        nominal = F.forward(x, beta, 0.5)
        dv = F.backward(np.full(n, 1.0 / n))
        rho = F.forward(x, beta)
        S.set_E(mat["E"] * (EMIN + (1 - EMIN) * rho ** 3))
        dC, C, s2 = np.zeros(n), 0.0, {}
        for c, f in cases.items():
            U[c] = S.solve(f, U.get(c), tol=1e-3)
            ensure()
            ce = quad(KE, S.conn, U[c], U[c])
            C += float((rho ** 3 * ce).sum())
            dC -= 3 * rho ** 2 * ce
            s2[c] = np.sqrt(np.maximum(quad(form, S.conn, U[c], U[c]), 1e-30)) * unit
        cg = S.iters
        solid = rho > 0.5
        util = np.max([np.sqrt(rho) * s for s in s2.values()], axis=0)
        peak = float(np.percentile(util[solid], PCT)) if solid.any() else 9.9
        C0 = C0 or C
        dJ = (1 - gamma) * dC / C
        if k > 0.12:
            pn, dS = stress_term(S, rho, s2, U, A, form, unit, KE, max(peak, 1e-9))
            ramp = min(1.0, (k - 0.12) / 0.15)
            dJ += gamma * ramp * dS / pn
        v = float(nominal.mean())
        # material budget: hold it, or steer to the safety factor
        want = peak * calib * sf * 1.04  # small margin so the final check lands above the target
        need_v = v * min(1.25, max(0.2, want)) ** 0.8
        tgt = need_v if goal == "weight" else top if goal == "strength" else need_v + bal * (top - need_v)
        tgt = min(top, max(floor, tgt, vmin))
        rate = 0.05 if k < 0.8 else 0.025
        vol = min(max(tgt, v * (1 - rate)), v * (1 + rate), top)
        dj = F.backward(dJ)
        act = ~passive[mask]
        xn = opt.step(x, dj, dv, vol - v, 0.2 if k < 0.8 else 0.1)
        chg = float(np.abs(xn - x)[act].max())
        x = xn
        full = np.zeros(grid.shape, np.float32)
        full[mask] = nominal
        uf = np.zeros(grid.shape, np.float32)
        uf[mask] = util * calib
        frame(it, *geometry.preview(full, uf, grid))
        row = dict(type="iter", it=it, of=max(phase_end, it), volume=v, sf=1 / max(peak * calib, 1e-6), compliance=C / C0,
                   beta=beta, change=chg, cg=cg, dt=time.time() - ti, elapsed=time.time() - t0)
        hist.append(row)
        emit(row)
        finish = stopped() == 1
        # settle early once sharp and steady
        steady = beta >= beta_max and len(hist) > 6 and abs(hist[-1]["volume"] - hist[-5]["volume"]) < 0.003 and chg < 0.02
        if not (it >= phase_end or steady or finish):
            continue

        emit(dict(type="stage", text="Building the final shape and checking its stress"))
        try:
            res = finalise(part, setup, cfg, grid, passive, full, fixed_seed, build, ex)
        except Exception as e:
            if best is None and (finish or rounds >= 5):
                raise
            emit(dict(type="warn", text=f"Check {rounds + 1}: {e}"))
            res = None
            calib *= 1.35  # too thin to hold together: ask for more material
        if res:
            real = res["check"]["peak"]
            res["sf"] = 1 / real
            res["it"] = it
            emit(dict(type="check", it=it, sf=res["sf"], mass=res["mass"], volume=res["volume_frac"]))
            ok = res["sf"] >= sf
            better = best is None or (ok and not best["ok"]) or (ok == best["ok"] and (
                res["sf"] > best["sf"] if goal == "strength" or not ok else res["mass"] < best["mass"]))
            res["ok"] = ok
            if better:
                best = res
            off = res["sf"] / sf
            # a missed check must be answered with more material, or the next round can drift back to the same shape
            vmin = 0.0 if ok else v * min(1.2, max(1.05, 1.03 / off))
            calib *= real / max(peak * calib, 1e-9)
        done = res and (goal == "strength" or 1.0 <= off <= 1.1 or (goal == "combined" and ok))
        # keep correcting while the target is missed and each round still helps
        if finish or done or (best and rounds >= (3 if best["ok"] else 10)) or (best and not best["ok"] and v >= top - 0.005 and rounds):
            break
        rounds += 1
        phase_end = it + max(10, N // 5)
        emit(dict(type="stage", text=f"Adjusting material to hit safety factor {sf:g} (round {rounds})"))

    if best.get("trimmed") is False:
        emit(dict(type="warn", text="The CAD surface is not cleanly closed, so the result follows the voxel mesh instead of your exact faces. Use a finer mesh, or repair the part in CAD."))
    if best["check"].get("note"):
        emit(dict(type="warn", text=best["check"]["note"]))
    emit(dict(type="stage", text="Writing files"))
    geometry.export(part, best, cfg, outdir, emit)
    V, T = best["mesh"]
    dV, dT = geometry.refine(V, T, 2.5 * h)
    frame(it + 1, dV, dT, geometry.sample(best["check"]["field"], best["mask"], grid, dV))
    full_mass = part.volume * mat["rho"] / 1000
    emit(dict(type="done", frame=it + 1, picked=best["it"], sf=best["sf"], sf_range=best["sf_range"], ok=bool(best["ok"]), target_sf=sf, goal=goal,
              mass=best["mass"], mass0=full_mass, volume_frac=best["volume_frac"], disp=best["check"]["disp"],
              peak_mpa=best["check"]["peak"] * mat["sxy"], max_mpa=best["check"]["max"] * mat["sxy"],
              dims=np.ptp(V, axis=0).tolist(), triangles=len(T), step_kind=best.get("step_kind"),
              overhang=geometry.overhang_area(V, T, build), elapsed=time.time() - t0))


class TooBig(Exception):
    pass


def finer(part, grid, cfg):
    """Second mesh for the stress check, about 1.4 times finer. Built once per run."""
    if not hasattr(grid, "fine"):
        try:
            grid.fine = Grid(part, part.volume / grid.h ** 3 * 2.8)
        except ValueError as e:
            raise TooBig("the part is too large in its bounding box") from e
    return grid.fine


def finalise(part, setup, cfg, grid, passive, rho, seeds, build, ex):
    """Smooth CAD-trimmed solid plus its own FEA. Thickens slightly if thin members were lost in smoothing."""
    err = None
    for thicken in (0.0, 0.12, 0.22):
        try:
            return _finalise(part, setup, cfg, grid, rho, seeds, build, ex, thicken)
        except Exception as e:
            err = e
    raise err


def _finalise(part, setup, cfg, grid, rho, seeds, build, ex, thicken):
    pr, mat = cfg["printer"], cfg["printer"]["material"]
    res = geometry.solidify(part, grid, rho, ex, thicken)
    V, T = res["mesh"]
    m = voxelize(V, T, grid.origin, grid.h, grid.shape) & grid.mask
    m = connected(m, seeds & m)
    if not m.any():
        raise RuntimeError("no material reaches the fixtures yet")
    rel, fill = infill_rel(grid, m, pr)
    res["check"] = chk = analyse(grid, m, part, setup, mat, build[0], cfg.get("device", "auto"), rel)
    # the answer moves with voxel size, so check the same shape on a finer mesh and trust the worse one
    sfs = [1 / chk["peak"]]
    try:
        g2 = finer(part, grid, cfg)
        m2 = voxelize(V, T, g2.origin, g2.h, g2.shape) & g2.mask
        s2 = np.zeros(g2.shape, bool)
        for it in setup["fixtures"]:
            s2 |= skin(g2, part, it["faces"], g2.h)
        m2 = connected(m2, s2 & m2)
        if not m2.any():
            raise RuntimeError("no material reaches the fixtures on the finer mesh")
        try:
            c2 = analyse(g2, m2, part, setup, mat, build[0], cfg.get("device", "auto"), infill_rel(g2, m2, pr)[0])
        except MemoryError:
            raise
        except Exception as e:   # the shape already passed on the working mesh; do not lose it to the second opinion
            raise TooBig(str(e)[:120] or type(e).__name__) from e
        sfs.append(1 / c2["peak"])
        for k in ("peak", "max", "disp"):
            chk[k] = max(chk[k], c2[k])
    except (MemoryError, TooBig) as e:
        chk["note"] = f"The finer-mesh stress check was skipped ({str(e) or 'out of memory'}). The safety factor comes from one mesh only."
    res["sf_range"] = [min(sfs), max(sfs)]
    res["mask"] = m
    res["volume_frac"] = res["volume"] / part.volume
    res["mass"] = res["volume"] * mat["rho"] / 1000 * float(fill.mean())
    return res
