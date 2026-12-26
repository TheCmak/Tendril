"""Voxel model of the part: which voxels are solid, clamped, loaded or preserved."""
import math
import numpy as np
from numba import njit, prange
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .fea import CORNERS

RES = {"draft": 40_000, "standard": 150_000, "fine": 500_000, "ultra": 1_200_000}


@njit(cache=True)
def _hits(V, T, ox, oy, h, nx, ny, cnt, buf):
    """z-crossings of vertical rays through voxel centres (slightly offset off grid lines)."""
    for t in range(len(T)):
        a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-14:
            continue
        i0 = max(0, int(math.ceil((min(a[0], b[0], c[0]) - ox) / h)))
        i1 = min(nx - 1, int(math.floor((max(a[0], b[0], c[0]) - ox) / h)))
        j0 = max(0, int(math.ceil((min(a[1], b[1], c[1]) - oy) / h)))
        j1 = min(ny - 1, int(math.floor((max(a[1], b[1], c[1]) - oy) / h)))
        for i in range(i0, i1 + 1):
            x = ox + i * h
            for j in range(j0, j1 + 1):
                y = oy + j * h
                u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
                v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
                if u >= 0 and v >= 0 and u + v <= 1:
                    k = cnt[i, j]
                    if k < buf.shape[2]:
                        buf[i, j, k] = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                    cnt[i, j] = k + 1


@njit(parallel=True, cache=True)
def _fill(cnt, buf, oz, h, out):
    for i in prange(out.shape[0]):
        for j in range(out.shape[1]):
            n = cnt[i, j]
            if n < 2:
                continue
            z = np.sort(buf[i, j, :n])
            for q in range(0, n - 1, 2):
                k0 = max(0, int(math.ceil((z[q] - oz) / h)))
                k1 = min(out.shape[2] - 1, int(math.floor((z[q + 1] - oz) / h)))
                for k in range(k0, k1 + 1):
                    out[i, j, k] = True


def voxelize(V, T, origin, h, shape):
    nx, ny, nz = shape
    ox, oy, oz = origin + h / 2
    e = h * 1.234e-4  # keep rays off mesh edges
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    cnt = np.zeros((nx, ny), np.int64)
    _hits(V, T, ox + e, oy + 0.77 * e, h, nx, ny, cnt, np.zeros((nx, ny, 0)))
    buf = np.zeros((nx, ny, max(2, cnt.max())))
    cnt[:] = 0
    _hits(V, T, ox + e, oy + 0.77 * e, h, nx, ny, cnt, buf)
    out = np.zeros(shape, np.bool_)
    _fill(cnt, buf, oz, h, out)
    return out


def sample_face(V, T, step):
    """Even area samples on triangles: points, outward normals, areas."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    N = np.cross(b - a, c - a)
    A = np.linalg.norm(N, axis=1) / 2
    ok = A > 1e-12
    a, b, c, N, A = a[ok], b[ok], c[ok], N[ok], A[ok]
    size = np.sqrt(np.max([((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1), ((a - c) ** 2).sum(1)], axis=0))
    ns = np.maximum(1, np.ceil(size / step)).astype(int)
    P, Q, W = [], [], []
    for n in np.unique(ns):
        s = np.flatnonzero(ns == n)
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        up = (i + j) < n
        dn = (i + j) < n - 1
        uv = np.concatenate([np.stack([i[up] + 1 / 3, j[up] + 1 / 3], 1), np.stack([i[dn] + 2 / 3, j[dn] + 2 / 3], 1)]) / n
        p = a[s, None] + uv[None, :, :1] * (b - a)[s, None] + uv[None, :, 1:] * (c - a)[s, None]
        P.append(p.reshape(-1, 3))
        Q.append(np.repeat(N[s] / (2 * A[s, None]), len(uv), 0))
        W.append(np.repeat(A[s] / len(uv), len(uv)))
    return np.concatenate(P), np.concatenate(Q), np.concatenate(W)


def planes(setup):
    """Symmetry planes from the setup: {axis index: position in mm}."""
    return {"xyz".index(k): float(v) for k, v in (setup.get("symmetry") or {}).items() if v is not None}


def flip(a, ax, c, fill=None):
    """Mirror along ax so index i reads c - i. Cells with no partner get `fill`, or keep their own value."""
    i = c - np.arange(a.shape[ax])
    ok = (i >= 0) & (i < a.shape[ax])
    out = np.take(a, np.clip(i, 0, a.shape[ax] - 1), ax)
    ok = ok.reshape([-1 if d == ax else 1 for d in range(a.ndim)])
    return np.where(ok, out, a if fill is None else fill)


def mirrored(a, sym):
    """Boolean field plus all its mirror images."""
    for ax, c in sym.items():
        a = a | flip(a, ax, c, False)
    return a


class Grid:
    def __init__(self, part, target, sym=None, hmax=None):
        lo, hi = part.bounds
        # near the target size, pick the voxel that divides the part's dimensions most evenly
        d = hi - lo
        c = hmax * np.linspace(0.96, 1.0, 81) if hmax else (part.volume / target) ** (1 / 3) * np.linspace(0.93, 1.07, 141)
        miss = np.abs(np.maximum(1, np.round(d / c[:, None])) * c[:, None] - d) / d
        self.h = h = float(c[np.argmin(miss.sum(1))])
        n = np.maximum(1, np.ceil(d / h - 0.1)).astype(int)
        # centre the voxel block on the part
        self.origin = (lo + hi) / 2 - n * h / 2
        # nudge it (a quarter voxel at most) so each symmetry plane maps voxels exactly onto voxels
        self.sym = {}
        for ax, p in (sym or {}).items():
            q = 2 * (p - self.origin[ax]) / h
            off = q - round(q)
            self.origin[ax] += off * h / 2
            if abs(off) > 1e-3:
                n[ax] += 1
                if off > 0:
                    self.origin[ax] -= h
            self.sym[ax] = round(2 * (p - self.origin[ax]) / h) - 1
        self.shape = tuple(int(x) for x in n)
        if np.prod(n) > 60_000_000:
            raise ValueError("The part is too sparse in its bounding box for this resolution. Use a coarser mesh.")
        self.mask = voxelize(part.V, part.T, self.origin, h, self.shape)

    def solid_ids(self):
        return np.argwhere(self.mask)


def skin(grid, part, face_ids, depth):
    """Voxels of the part within `depth` of the given faces."""
    out = np.zeros(grid.shape, bool)
    if not face_ids:
        return out
    T = part.T[np.isin(part.tri_face, face_ids)]
    P, _, _ = sample_face(part.V, T, grid.h * 0.7)
    lo = np.maximum(0, np.floor((P.min(0) - depth - grid.origin) / grid.h).astype(int) - 1)
    hi = np.minimum(grid.shape, np.ceil((P.max(0) + depth - grid.origin) / grid.h).astype(int) + 1)
    ijk = np.argwhere(grid.mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
    if len(ijk):
        d, _ = cKDTree(P).query(grid.origin + (ijk + 0.5) * grid.h, distance_upper_bound=max(depth, 0.87 * grid.h))
        k = ijk[np.isfinite(d)]
        out[k[:, 0], k[:, 1], k[:, 2]] = True
    return out


def connected(mask, seeds):
    """Face-connected region(s) of mask that touch seeds."""
    lab, n = label(mask)
    keep = np.unique(lab[seeds & mask])
    return np.isin(lab, keep[keep > 0])


class BC:
    """Fixtures and loads mapped onto the nodes of a voxel mask."""

    def __init__(self, grid, mask, part, fixtures, loads):
        self.grid = grid
        ns = np.array(grid.shape) + 1
        ijk = np.argwhere(mask)
        cnt = np.zeros(ns, np.int8)
        for c in CORNERS:
            np.add.at(cnt, tuple((ijk + c).T), 1)
        self.surf = np.argwhere((cnt > 0) & (cnt < 8))
        tree = cKDTree(grid.origin + self.surf * grid.h)
        self.lock = {}
        lockgrid = np.zeros((*ns, 3), bool)
        self.fix_nodes = []
        for fx in fixtures:
            P, _, _ = self._samples(part, fx["faces"])
            d, i = tree.query(P)
            nn = self.surf[np.unique(i[d < 1.8 * grid.h])]
            if not len(nn):
                raise ValueError(f"Fixture '{fx['name']}' has no material left to hold on to.")
            for a in range(3):
                if fx["lock"][a]:
                    lockgrid[nn[:, 0], nn[:, 1], nn[:, 2], a] = True
            self.fix_nodes.append(nn)
        self.lockgrid = lockgrid
        self.cases, self.totals = {}, []
        for ld in loads:
            P, N, W = self._samples(part, ld["faces"])
            F = load_vectors(ld, P, N, W)
            d, i = tree.query(P)
            ok = d < 1.8 * grid.h
            if W[ok].sum() < 0.3 * W.sum():
                raise ValueError(f"Load '{ld['name']}' has lost the material it acts on.")
            # keep the total exact even if a few samples found no node
            total = F.sum(0)
            F, i = F[ok], i[ok]
            if ld["type"] != "torque":
                F = F + (total - F.sum(0)) * (W[ok] / W[ok].sum())[:, None]
            f = self.cases.setdefault(int(ld.get("case", 1)), np.zeros((*ns, 3)))
            nn = self.surf[i]
            np.add.at(f, tuple(nn.T), F)
            arm = grid.origin + nn * grid.h
            c = P.mean(0)
            self.totals.append(dict(name=ld["name"], force=F.sum(0).tolist(), moment=np.cross(arm - c, F).sum(0).tolist(), center=c.tolist()))

    def _samples(self, part, face_ids):
        T = part.T[np.isin(part.tri_face, face_ids)]
        if not len(T):
            raise ValueError("A fixture or load refers to a face that is not in this part.")
        return sample_face(part.V, T, self.grid.h * 0.5)

    def fixed(self, nodes):
        return self.lockgrid[nodes[:, 0], nodes[:, 1], nodes[:, 2]]

    def force(self, case, nodes):
        return self.cases[case][nodes[:, 0], nodes[:, 1], nodes[:, 2]]

    def check(self):
        """Rigid-body motions must all be blocked."""
        n = np.argwhere(self.lockgrid.any(-1))
        L = self.lockgrid[n[:, 0], n[:, 1], n[:, 2]]
        X = (n - n.mean(0)) / max(1.0, np.ptp(n, axis=0).max())
        rows = []
        for a in range(3):
            x = X[L[:, a]]
            if len(x):
                R = np.zeros((len(x), 6))
                R[:, a] = 1
                b, c = (a + 1) % 3, (a + 2) % 3
                R[:, 3 + b] = x[:, c]
                R[:, 3 + c] = -x[:, b]
                rows.append(R)
        s = np.linalg.svd(np.concatenate(rows), compute_uv=False) if rows else np.zeros(6)
        if len(s) < 6 or s[-1] < 1e-3 * s[0]:
            raise ValueError("The part can still slide or spin. Add a fixture or lock more axes.")


def load_vectors(ld, P, N, W):
    """Force on each sample point, in newtons."""
    w = W / W.sum()
    if ld["type"] == "pressure":
        return -N * W[:, None] * ld["value"]
    if ld["type"] == "torque":
        ax = np.array(ld["direction"], float)
        ax /= np.linalg.norm(ax)
        r = P - np.array(ld.get("origin") or P.mean(0))
        r = r - (r @ ax)[:, None] * ax
        t = np.cross(ax, r)
        m = (w * (r ** 2).sum(1)).sum()
        if m < 1e-9:
            raise ValueError(f"Torque '{ld['name']}' has no lever arm on that face.")
        F = t * w[:, None] * (ld["value"] * 1000 / m)
        return F
    d = np.array(ld["direction"], float)
    if np.linalg.norm(d) < 1e-9:
        raise ValueError(f"Load '{ld['name']}' has no direction.")
    return np.outer(w, d / np.linalg.norm(d) * ld["value"])


def quads(mask, cls):
    """Boundary faces of the voxel mask: (q,4,3) corner indices and class per quad."""
    M = np.pad(mask, 1)
    Q, C = [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (0, 1):
            nb = np.roll(M, 1 if s == 0 else -1, a)
            ijk = np.argwhere(M & ~nb) - 1
            q = np.repeat(ijk[:, None], 4, 1)
            q[:, :, a] += s
            loop = [(0, 0), (1, 0), (1, 1), (0, 1)] if s else [(0, 0), (0, 1), (1, 1), (1, 0)]
            for k, (u, v) in enumerate(loop):
                q[:, k, b] += u
                q[:, k, c] += v
            Q.append(q)
            C.append(cls[ijk[:, 0], ijk[:, 1], ijk[:, 2]])
    return np.concatenate(Q), np.concatenate(C)
