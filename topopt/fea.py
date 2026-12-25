"""Voxel finite elements: multigrid-preconditioned conjugate gradients.

8-node hexahedra with incompatible bending modes (statically condensed), so
members only two or three voxels thick bend with the right stiffness.
Only voxels inside the part are stored. Coarse levels are exact Galerkin
projections, which keeps CG iteration counts low at high solid/void contrast.
"""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from numba import njit, prange

CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
SGN = CORNERS * 2.0 - 1.0
FAST = dict(cache=True, fastmath=True)
DEGREE = 3  # Chebyshev smoother degree


def elasticity(nu):
    d = np.zeros((6, 6))
    d[:3, :3] = nu
    d[[0, 1, 2], [0, 1, 2]] = 1 - nu
    d[[3, 4, 5], [3, 4, 5]] = (1 - 2 * nu) / 2
    return d / ((1 + nu) * (1 - 2 * nu))


def _strain_cols(g):
    """Strain rows (xx,yy,zz,xy,yz,zx) for a scalar-shape gradient g -> 6x3."""
    x, y, z = g
    return np.array([[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]], float)


def _B(p):
    """Compatible (6x24) and incompatible (6x9) strain matrices at p in [-1,1]^3, unit cube."""
    Bu = []
    for s in SGN:
        t = 1 + s * p
        Bu.append(_strain_cols(2 * np.array([s[0] * t[1] * t[2], s[1] * t[0] * t[2], s[2] * t[0] * t[1]]) / 8))
    Ba = [_strain_cols(2 * np.eye(3)[m] * (-2 * p[m])) for m in range(3)]
    return np.hstack(Bu), np.hstack(Ba)


def element(nu):
    """Unit cube, E=1: stiffness, centroid B, and B at the 8 Gauss points."""
    D = elasticity(nu)
    gp = SGN / np.sqrt(3)
    Bs = [_B(p) for p in gp]
    w = 1 / 8
    Kuu = sum(b.T @ D @ b for b, _ in Bs) * w
    Kua = sum(b.T @ D @ a for b, a in Bs) * w
    Kaa = sum(a.T @ D @ a for _, a in Bs) * w
    rec = -np.linalg.solve(Kaa, Kua.T)
    K = Kuu + Kua @ rec
    return (K + K.T) / 2, D, _B(np.zeros(3))[0], np.array([b + a @ rec for b, a in Bs])


# ------------------------------------------------------------------ kernels
@njit(parallel=True, **FAST)
def _apply0(KE, E, conn, slab, u, f):
    f[:] = 0
    ns = len(slab) - 1
    for par in range(2):
        for s in prange((ns + 1 - par) // 2):
            ue = np.empty(24, u.dtype)
            fe = np.empty(24, u.dtype)
            for e in range(slab[2 * s + par], slab[2 * s + par + 1]):
                Ee = E[e]
                for a in range(8):
                    n = conn[e, a]
                    for d in range(3):
                        ue[3 * a + d] = u[n, d]
                fe[:] = 0
                for j in range(24):
                    c = ue[j] * Ee
                    for i in range(24):
                        fe[i] += KE[j, i] * c
                for a in range(8):
                    n = conn[e, a]
                    for d in range(3):
                        f[n, d] += fe[3 * a + d]


@njit(parallel=True, **FAST)
def _apply1(K, conn, slab, u, f):
    f[:] = 0
    ns = len(slab) - 1
    for par in range(2):
        for s in prange((ns + 1 - par) // 2):
            ue = np.empty(24, u.dtype)
            fe = np.empty(24, u.dtype)
            for e in range(slab[2 * s + par], slab[2 * s + par + 1]):
                for a in range(8):
                    n = conn[e, a]
                    for d in range(3):
                        ue[3 * a + d] = u[n, d]
                fe[:] = 0
                for j in range(24):
                    c = ue[j]
                    for i in range(24):
                        fe[i] += K[e, j, i] * c
                for a in range(8):
                    n = conn[e, a]
                    for d in range(3):
                        f[n, d] += fe[3 * a + d]


@njit(cache=True)
def _diag0(KE, E, conn, n):
    d = np.zeros((n, 3))
    for e in range(len(conn)):
        for a in range(8):
            for c in range(3):
                d[conn[e, a], c] += E[e] * KE[3 * a + c, 3 * a + c]
    return d


@njit(cache=True)
def _diag1(K, conn, n):
    d = np.zeros((n, 3))
    for e in range(len(conn)):
        for a in range(8):
            for c in range(3):
                d[conn[e, a], c] += K[e, 3 * a + c, 3 * a + c]
    return d


@njit(parallel=True, **FAST)
def _csr3(ptr, idx, w, x, y):
    for i in prange(len(ptr) - 1):
        a = b = c = x.dtype.type(0)
        for k in range(ptr[i], ptr[i + 1]):
            j = idx[k]
            a += w[k] * x[j, 0]
            b += w[k] * x[j, 1]
            c += w[k] * x[j, 2]
        y[i, 0] = a
        y[i, 1] = b
        y[i, 2] = c


@njit(cache=True, fastmath=True)
def _project(Ke, p, T, out):
    """out += (p x I3)^T Ke (p x I3)"""
    T[:] = 0
    for b in range(8):
        for B in range(8):
            w = p[b, B]
            if w != 0:
                for d in range(3):
                    for r in range(24):
                        T[3 * B + d, r] += w * Ke[3 * b + d, r]
    for b in range(8):
        for B in range(8):
            w = p[b, B]
            if w != 0:
                for r in range(24):
                    for d in range(3):
                        out[r, 3 * B + d] += w * T[r, 3 * b + d]


@njit(parallel=True, **FAST)
def _galerkin0(KE, E, conn, free, child, cp, CP, M, out):
    for c in prange(len(child)):
        out[c] = 0
        T = np.empty((24, 24), np.float32)
        Km = np.empty((24, 24), np.float32)
        for k in range(8):
            e = child[c, k]
            if e < 0:
                continue
            clamped = False
            for a in range(8):
                for d in range(3):
                    if free[conn[e, a], d] == 0:
                        clamped = True
            if clamped:
                for a in range(8):
                    for d in range(3):
                        fa = free[conn[e, a], d] * E[e]
                        for b in range(8):
                            for g in range(3):
                                Km[3 * a + d, 3 * b + g] = KE[3 * a + d, 3 * b + g] * fa * free[conn[e, b], g]
                _project(Km, CP[k], T, out[c])
            else:
                for i in range(24):
                    for j in range(24):
                        out[c, i, j] += M[k, i, j] * E[e]


@njit(parallel=True, **FAST)
def _galerkin1(K, child, CP, out):
    for c in prange(len(child)):
        out[c] = 0
        T = np.empty((24, 24), np.float32)
        for k in range(8):
            if child[c, k] >= 0:
                _project(K[child[c, k]], CP[k], T, out[c])


@njit(parallel=True, **FAST)
def _cheb(d, r, dinv, a, b):
    """d = a*d + b*D^-1 r"""
    a = np.float32(a)
    b = np.float32(b)
    for i in prange(len(d)):
        for k in range(3):
            d[i, k] = a * d[i, k] + b * dinv[i, k] * r[i, k]


@njit(parallel=True, **FAST)
def _dot(a, b):
    s = 0.0
    for i in prange(len(a)):
        s += a[i, 0] * b[i, 0] + a[i, 1] * b[i, 1] + a[i, 2] * b[i, 2]
    return s


@njit(parallel=True, **FAST)
def _xpay(x, a, y):
    """y = x + a*y"""
    for i in prange(len(x)):
        for d in range(3):
            y[i, d] = x[i, d] + a * y[i, d]


@njit(parallel=True, **FAST)
def _axpy(a, x, y):
    for i in prange(len(x)):
        for d in range(3):
            y[i, d] += a * x[i, d]


@njit(parallel=True, **FAST)
def quad(S, conn, u, v):
    """u_e^T S v_e per element."""
    out = np.empty(len(conn))
    for e in prange(len(conn)):
        t = 0.0
        for a in range(8):
            for d in range(3):
                ua = u[conn[e, a], d]
                acc = 0.0
                for b in range(8):
                    for g in range(3):
                        acc += S[3 * a + d, 3 * b + g] * v[conn[e, b], g]
                t += ua * acc
        out[e] = t
    return out


class _Level:
    pass


# corner b of child k expressed in the parent's 8 corners
_CP = np.zeros((8, 8, 8), np.float32)
for _k in range(8):
    for _b in range(8):
        _p = (CORNERS[_k] + CORNERS[_b]) / 2
        _CP[_k, _b] = np.prod(np.where(CORNERS == 1, _p, 1 - _p), axis=1)


class Solver:
    """K(E) u = f on the voxels of `mask`. Displacement in mm, force in N, E in MPa."""

    def __init__(self, mask, h, nu, fixed):
        """fixed: callable(node_ijk) -> (n,3) bool array of locked dofs."""
        self.h, self.mask = h, mask
        KE, self.D, self.Bc, self.Bg = element(nu)
        self.KE = KE * h
        self.KE32 = self.KE.astype(np.float32)
        ijk = np.argwhere(mask).astype(np.int64)
        shape = np.array(mask.shape)
        self.levels = []
        while True:
            L = _Level()
            ns = shape + 1
            nid = (ijk[:, None, :] + CORNERS[None]) @ np.array([ns[1] * ns[2], ns[2], 1])
            uniq, inv = np.unique(nid, return_inverse=True)
            L.conn = inv.reshape(-1, 8).astype(np.int32)
            L.nodes = np.stack(np.unravel_index(uniq, ns), 1)
            L.n, L.ns, L.uniq = len(uniq), ns, uniq
            L.slab = np.concatenate([[0], np.flatnonzero(np.diff(ijk[:, 0])) + 1, [len(ijk)]]).astype(np.int64)
            # slabs that are not neighbours in x may still share a colour; keep parity = x parity
            xs = ijk[L.slab[:-1], 0]
            if len(xs) > 1 and np.any(np.diff(xs) != 1):
                full = np.searchsorted(ijk[:, 0], np.arange(ijk[0, 0], ijk[-1, 0] + 2))
                L.slab = full.astype(np.int64)
            self.levels.append(L)
            if L.n <= 500 or min(shape) <= 1 and L.n <= 1500 or max(shape) <= 2:
                break
            cshape = (shape + 1) // 2
            cid = (ijk // 2) @ np.array([cshape[1] * cshape[2], cshape[2], 1])
            cu, cinv = np.unique(cid, return_inverse=True)
            L.child = np.full((len(cu), 8), -1, np.int32)
            L.child[cinv, (ijk % 2) @ np.array([4, 2, 1])] = np.arange(len(ijk))
            ijk, shape = np.stack(np.unravel_index(cu, cshape), 1).astype(np.int64), cshape
        for a, b in zip(self.levels[:-1], self.levels[1:]):
            lo, odd = a.nodes // 2, a.nodes % 2
            rows, cols, vals = [], [], []
            for c in CORNERS:
                w = np.prod(np.where(odd == 1, 0.5, np.where(c == 1, 0.0, 1.0)), axis=1)
                k = np.flatnonzero(w)
                key = (lo[k] + c) @ np.array([b.ns[1] * b.ns[2], b.ns[2], 1])
                rows.append(k); cols.append(np.searchsorted(b.uniq, key)); vals.append(w[k])
            P = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                               (np.concatenate(rows), np.concatenate(cols))), shape=(a.n, b.n))
            R = P.T.tocsr()
            a.P = (P.indptr, P.indices, P.data)
            a.R = (R.indptr, R.indices, R.data)
        for L in self.levels:
            L.r, L.x, L.t, L.d, L.w = (np.zeros((L.n, 3), np.float32) for _ in range(5))
        L0 = self.levels[0]
        self.nodes, self.conn, self.n = L0.nodes, L0.conn, L0.n
        self.free = (~fixed(L0.nodes)).astype(np.float32)
        self.M = np.zeros((8, 24, 24), np.float32)
        T = np.zeros((24, 24), np.float32)
        for k in range(8):
            _project(self.KE32, _CP[k], T, self.M[k])
        for a, b in zip(self.levels[:-1], self.levels[1:]):
            b.K = np.empty((len(a.child), 24, 24), np.float32)
        dk = np.diag(self.KE)
        # rigorous bound on eig(D^-1 K), whatever the density field
        self.levels[0].lam = float(np.linalg.eigvalsh(self.KE / np.sqrt(np.outer(dk, dk))).max())
        rng = np.random.default_rng(1)
        for L in self.levels[1:]:
            L.v = rng.standard_normal((L.n, 3)).astype(np.float32)
        self.iters = 0

    def set_E(self, E):
        self.E = np.ascontiguousarray(E, np.float64)
        self.E32 = self.E.astype(np.float32)
        L0 = self.levels[0]
        d = _diag0(self.KE, self.E, L0.conn, L0.n)
        L0.dinv = (self.free / d).astype(np.float32)
        for i, L in enumerate(self.levels[1:]):
            up = self.levels[i]
            if i == 0:
                _galerkin0(self.KE32, self.E32, up.conn, self.free, up.child, _CP, _CP, self.M, L.K)
            else:
                _galerkin1(up.K, up.child, _CP, L.K)
            d = _diag1(L.K, L.conn, L.n)
            L.dinv = np.where(d > 1e-9 * d.max(), 1 / np.maximum(d, 1e-30), 0).astype(np.float32)
        for i in range(1, len(self.levels) - 1):  # power iteration, warm-started between calls
            L = self.levels[i]
            for _ in range(10):
                self._amul(i, L.v, L.t)
                L.t *= L.dinv
                lam = float(np.linalg.norm(L.t) / max(np.linalg.norm(L.v), 1e-30))
                L.v[:] = L.t / max(np.linalg.norm(L.t), 1e-30) + 1e-6
            L.lam = 1.3 * lam
        B = self.levels[-1]
        Ke = B.K if len(self.levels) > 1 else self.KE[None] * self.E[:, None, None]
        dof = (B.conn[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
        A = np.zeros((3 * B.n, 3 * B.n))
        np.add.at(A, (dof[:, :, None], dof[:, None, :]), Ke)
        if len(self.levels) == 1:
            fr = self.free.ravel().astype(float)
            A *= fr[:, None] * fr[None]
        dg = np.diag(A).copy()
        dead = dg <= 1e-9 * dg.max()
        A[dead] = 0; A[:, dead] = 0
        A[np.diag_indices_from(A)] = np.where(dead, 1.0, dg * (1 + 1e-6))
        self.chol = cho_factor(A, check_finite=False)

    def _amul(self, i, u, f):
        L = self.levels[i]
        if i == 0:
            _apply0(self.KE32, self.E32, L.conn, L.slab, u, f)
            f *= self.free
        else:
            _apply1(L.K, L.conn, L.slab, u, f)

    def _smooth(self, i, zero):
        """Chebyshev-Jacobi on level i; `zero` means the initial guess is zero."""
        L = self.levels[i]
        lo, hi = L.lam / 12, L.lam
        th, de = (hi + lo) / 2, (hi - lo) / 2
        sg = th / de
        rho = 1 / sg
        if zero:
            L.t[:] = L.r
        else:
            self._amul(i, L.x, L.t)
            np.subtract(L.r, L.t, out=L.t)
        L.d[:] = 0
        _cheb(L.d, L.t, L.dinv, 0.0, 1 / th)
        if zero:
            L.x[:] = L.d
        else:
            L.x += L.d
        for _ in range(DEGREE - 1):
            self._amul(i, L.d, L.w)
            L.t -= L.w
            rn = 1 / (2 * sg - rho)
            _cheb(L.d, L.t, L.dinv, rn * rho, 2 * rn / de)
            rho = rn
            L.x += L.d

    def _cycle(self, i):
        """Solve level i for L.r into L.x (symmetric V-cycle)."""
        L = self.levels[i]
        if i == len(self.levels) - 1:
            L.x[:] = cho_solve(self.chol, L.r.astype(np.float64).ravel(), check_finite=False).reshape(-1, 3)
            return
        self._smooth(i, True)
        self._amul(i, L.x, L.t)
        np.subtract(L.r, L.t, out=L.t)
        C = self.levels[i + 1]
        _csr3(*L.R, L.t, C.r)
        self._cycle(i + 1)
        _csr3(*L.P, C.x, L.t)
        if i == 0:
            L.t *= self.free
        L.x += L.t
        self._smooth(i, False)

    def solve(self, f, u0=None, tol=1e-4, maxit=300):
        L = self.levels[0]
        f = f * self.free
        u = np.zeros((L.n, 3)) if u0 is None else u0 * self.free
        Ap = np.empty_like(u)
        fn = np.sqrt(_dot(f, f))
        if fn == 0:
            return u * 0
        _apply0(self.KE, self.E, L.conn, L.slab, u, Ap)
        r = f - Ap * self.free
        p, rz, self.res = None, 0.0, np.sqrt(_dot(r, r)) / fn
        self.iters = 0
        while self.res > tol and self.iters < maxit:
            L.r[:] = r
            self._cycle(0)
            z = L.x.astype(np.float64)
            new = _dot(r, z)
            if p is None:
                p = z
            else:
                _xpay(z, new / rz, p)
            rz = new
            _apply0(self.KE, self.E, L.conn, L.slab, p, Ap)
            Ap *= self.free
            a = rz / _dot(p, Ap)
            _axpy(a, p, u)
            _axpy(-a, Ap, r)
            self.res = np.sqrt(_dot(r, r)) / fn
            self.iters += 1
        return u
