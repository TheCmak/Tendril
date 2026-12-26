"""Density field -> smooth, watertight, CAD-trimmed geometry."""
import numpy as np
import manifold3d as mf
import shapely
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, zoom
from shapely.geometry import Polygon
from skimage.measure import find_contours, marching_cubes

from . import cad
from .voxel import flip


class Part:
    def __init__(self, path):
        raw = cad.read_step(path)
        self.n_solids = len(cad.solids(raw))
        self.shape = cad.fuse(raw)
        self.bounds = cad.bounds(self.shape)
        self.volume = cad.volume(self.shape)
        size = float(np.linalg.norm(np.ptp(self.bounds, axis=0)))
        self.tol = float(np.clip(size / 3000, 0.01, 0.1))
        self.V, self.T, self.tri_face = cad.tessellate(self.shape, self.tol)
        self.faces = cad.face_info(self.shape)
        self.edges = cad.edge_lines(self.shape, self.tol)

    def manifold(self):
        v, t = cad.merge(self.V, self.T)
        m = mf.Manifold(mf.Mesh(v.astype(np.float32), t.astype(np.uint32)))
        if m.status() != mf.Error.NoError or m.volume() <= 0:
            return None
        return m


def iso(field, level, origin, h):
    f = np.pad(field, 1)
    if f.max() <= level or f.min() >= level:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    V, T, _, _ = marching_cubes(f, level, gradient_direction="ascent")
    V = (V - 0.5) * h + origin
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        T = T[:, ::-1]
    return V.astype(np.float32), T.astype(np.uint32)


def sample(util, mask, grid, V):
    """Per-vertex value from the voxel field, reading the nearest solid voxel."""
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    f = util[tuple(idx)]
    p = ((np.asarray(V) - grid.origin) / grid.h - 0.5).T
    return map_coordinates(f, p, order=1, mode="nearest").astype(np.float32)


def refine(V, T, size):
    """Smaller triangles for display, so stress shows across large flat faces too."""
    m = mf.Manifold(mf.Mesh(np.asarray(V, np.float32), np.asarray(T, np.uint32)))
    if m.status() != mf.Error.NoError or m.is_empty():
        return V, T
    o = m.refine_to_length(size).to_mesh()
    return np.array(o.vert_properties)[:, :3], np.array(o.tri_verts)


def preview(rho, util, grid):
    V, T = iso(gaussian_filter(rho, 0.5) * grid.mask, 0.45, grid.origin, grid.h)
    if not len(V):
        return V, T, np.zeros(0, np.float32)
    p = ((V - grid.origin) / grid.h - 0.5).T
    w = map_coordinates((rho > 0.5) * util, p, order=1, mode="nearest")
    n = map_coordinates((rho > 0.5).astype(np.float32), p, order=1, mode="nearest")
    return V, T, (w / np.maximum(n, 0.2)).astype(np.float32)


def _extend(rho, mask):
    """Carry densities past the part surface so the cut there comes from the CAD face, not from voxels."""
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return rho[tuple(idx)]


def _mirror_fill(f, mask, sym):
    """Where only one side of a symmetry plane has material, give the empty side the same densities."""
    for ax, c in sym.items():
        m2 = flip(mask, ax, c, False)
        f, mask = np.where(m2 & ~mask, flip(f, ax, c), f), mask | m2
    return f, mask


def _mirror_mean(fine, sym, k, pad):
    """Make the upsampled, padded field exactly symmetric."""
    for ax, c in sym.items():
        fine = (fine + flip(fine, ax, int(k) * (c + 1 + 2 * pad) - 1)) / 2
    return fine


def _drop_islands(m):
    bits = m.decompose()
    if len(bits) < 2:
        return m
    bits.sort(key=lambda b: -b.volume())
    big = [b for b in bits if b.volume() > 0.02 * bits[0].volume()]
    return big[0] if len(big) == 1 else mf.Manifold.compose(big) if hasattr(mf.Manifold, "compose") else mf.Manifold.batch_boolean(big, mf.OpType.Add)


def solidify(part, grid, rho, ex, thicken=0.0):
    return _extruded(part, grid, rho, ex, thicken) if ex is not None else _freeform(part, grid, rho, thicken)


def _freeform(part, grid, rho, thicken):
    pad = 3
    r, solid = _mirror_fill(rho, grid.mask, grid.sym)
    orig = part.manifold()
    # without a clean CAD volume to trim against, stay inside the voxels instead of growing past the part
    f = _extend(np.pad(r, pad), np.pad(solid, pad)) if orig is not None else np.pad(rho * grid.mask, pad)
    fine = zoom(f, 2, order=1, grid_mode=True, mode="nearest") if f.size < 6_000_000 else f
    k = fine.shape[0] / f.shape[0]
    fine = _mirror_mean(gaussian_filter(fine, 0.9 * k), grid.sym, k, pad)
    target = float(rho[grid.mask].mean())
    # threshold that preserves the optimised volume
    inner = np.repeat(np.repeat(np.repeat(np.pad(grid.mask, pad), int(k), 0), int(k), 1), int(k), 2)
    level = float(np.clip(np.quantile(fine[inner], 1 - target), 0.25, 0.6)) - thicken
    V, T = iso(fine, level, grid.origin - pad * grid.h, grid.h / k)
    m = mf.Manifold(mf.Mesh(V, T))
    if m.status() != mf.Error.NoError:
        raise RuntimeError(f"surface is not closed ({m.status()})")
    if orig is not None:
        m = m ^ orig
    m = _drop_islands(m).simplify(0.02 * grid.h)
    if m.is_empty():
        raise RuntimeError("no solid material left")
    out = m.to_mesh()
    return dict(mesh=(np.array(out.vert_properties)[:, :3], np.array(out.tri_verts)), volume=m.volume(), manifold=m, trimmed=orig is not None)


def _extruded(part, grid, rho, ax, thicken):
    cnt = grid.mask.sum(ax)
    prof = (rho * grid.mask).sum(ax) / np.maximum(cnt, 1)
    pad = 4
    sym = {[a for a in range(3) if a != ax].index(a): c for a, c in grid.sym.items() if a != ax}
    r, solid = _mirror_fill(prof, cnt > 0, sym)
    f = _extend(np.pad(r, pad), np.pad(solid, pad))
    fine = gaussian_filter(zoom(f, 4, order=1, grid_mode=True, mode="nearest"), 4.0)  # one voxel, removes staircase waves
    fine = _mirror_mean(fine, sym, 4, pad)
    inner = np.repeat(np.repeat(np.pad(cnt, pad), 4, 0), 4, 1)
    v, w = fine.ravel(), inner.ravel()
    o = np.argsort(-v)
    c = np.cumsum(w[o])
    level = float(np.clip(v[o][np.searchsorted(c, c[-1] * float(rho[grid.mask].mean()))], 0.25, 0.75)) - thicken
    o1, o2 = [a for a in range(3) if a != ax]
    org = grid.origin[[o1, o2]] - pad * grid.h
    region = None
    for ring in find_contours(np.pad(fine, 1), level):
        if len(ring) < 8:
            continue
        p = Polygon((ring - 1 + 0.5) * grid.h / 4 + org)
        p = p if p.is_valid else p.buffer(0)
        region = p if region is None else region.symmetric_difference(p)
    if region is None:
        raise RuntimeError("no solid material left")
    region = region.simplify(0.04 * grid.h).buffer(0)
    polys = [region] if region.geom_type == "Polygon" else [g for g in region.geoms if g.geom_type == "Polygon"]
    tiny = (1.5 * grid.h) ** 2
    rings = []
    for p in polys:
        if p.area < tiny:
            continue
        p = shapely.geometry.polygon.orient(p, 1.0)
        rings.append([list(p.exterior.coords)[:-1]] + [list(r.coords)[:-1] for r in p.interiors if Polygon(r).area > tiny])
    lo, hi = part.bounds[0][ax] - 1, part.bounds[1][ax] + 1
    s = cad.extrude_common(part.shape, rings, ax, lo, hi)
    sol = cad.solids(s)
    if len(sol) > 1:
        vols = [cad.volume(q) for q in sol]
        sol = [q for q, v in zip(sol, vols) if v > 0.02 * max(vols)]
        s = cad._compound(sol) if len(sol) > 1 else sol[0]
    V, T, _ = cad.tessellate(s, part.tol)
    V, T = cad.merge(V, T)
    return dict(mesh=(V.astype(np.float32), T.astype(np.uint32)), volume=cad.volume(s), brep=s)


def write_stl(path, V, T):
    V = np.asarray(V, np.float32)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, np.stack([a, b, c], 1)
    with open(path, "wb") as fh:
        fh.write(b"Tendril".ljust(80, b" "))
        fh.write(np.uint32(len(T)).tobytes())
        fh.write(rec.tobytes())


def to_bed(V, build):
    """Rotate so the chosen build direction points up (+Z) and the part sits on z=0."""
    ax, up = build
    cyc = [(ax + 1) % 3, (ax + 2) % 3, ax]
    P = np.asarray(V)[:, cyc].copy()
    if not up:
        P[:, 1] *= -1
        P[:, 2] *= -1
    P[:, 2] -= P[:, 2].min()
    P[:, :2] -= (P[:, :2].min(0) + P[:, :2].max(0)) / 2
    return P


def overhang_area(V, T, build):
    """Downward area steeper than 45 degrees that is not on the bed, mm2."""
    P = to_bed(V, build).astype(float)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    A = np.linalg.norm(n, axis=1)
    z = np.max([a[:, 2], b[:, 2], c[:, 2]], axis=0)
    return float(A[(n[:, 2] < -0.72 * A) & (z > 0.3)].sum() / 2)


STEP_TRIS = 6000  # keeps faceted STEP files light enough for SolidWorks


def export(part, res, cfg, outdir, emit):
    V, T = res["mesh"]
    b = cfg["printer"]["build"]
    write_stl(outdir / "result.stl", V, T)
    write_stl(outdir / "result_bed.stl", to_bed(V, (("xyz").index(b[1]), b[0] == "+")), T)
    try:
        if "brep" in res:
            cad.write_step(res["brep"], outdir / "result.step")
            res["step_kind"] = "exact"
            return
        m, tol = res["manifold"], 0.02
        while m.num_tri() > STEP_TRIS and tol < 1.5:
            m = res["manifold"].simplify(tol)
            tol *= 1.4
        o = m.to_mesh()
        s = cad.mesh_to_solid(np.array(o.vert_properties)[:, :3].astype(float), np.array(o.tri_verts))
        if abs(cad.volume(s) / m.volume() - 1) > 0.01:
            raise RuntimeError("solid volume mismatch")
        cad.write_step(s, outdir / "result.step")
        res["step_kind"] = "faceted"
        res["step_tol"] = tol
    except Exception as e:
        emit(dict(type="warn", text=f"STEP export failed ({e}). The STL is fine."))
