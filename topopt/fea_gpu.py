"""CUDA version of the solver in fea.py (NVIDIA Warp). Same maths, same results."""
import numpy as np
import warp as wp

from . import fea

wp.config.quiet = True
wp.config.log_level = getattr(wp, "LOG_WARNING", 30)


def available():
    try:
        wp.init()
        return wp.is_cuda_available()
    except Exception:
        return False


def free_bytes():
    return wp.get_device("cuda:0").free_memory


@wp.kernel
def apply0f(KE: wp.array2d(dtype=wp.mat33f), E: wp.array(dtype=wp.float32), conn: wp.array2d(dtype=wp.int32),
            u: wp.array(dtype=wp.vec3f), f: wp.array(dtype=wp.vec3f)):
    e = wp.tid()
    for a in range(8):
        s = wp.vec3f()
        for b in range(8):
            s = s + KE[a, b] * u[conn[e, b]]
        wp.atomic_add(f, conn[e, a], s * E[e])


@wp.kernel
def apply0d(KE: wp.array2d(dtype=wp.mat33d), E: wp.array(dtype=wp.float64), conn: wp.array2d(dtype=wp.int32),
            u: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d)):
    e = wp.tid()
    for a in range(8):
        s = wp.vec3d()
        for b in range(8):
            s = s + KE[a, b] * u[conn[e, b]]
        wp.atomic_add(f, conn[e, a], s * E[e])


@wp.kernel
def apply1(K: wp.array3d(dtype=wp.mat33f), conn: wp.array2d(dtype=wp.int32),
           u: wp.array(dtype=wp.vec3f), f: wp.array(dtype=wp.vec3f)):
    e = wp.tid()
    for a in range(8):
        s = wp.vec3f()
        for b in range(8):
            s = s + K[e, a, b] * u[conn[e, b]]
        wp.atomic_add(f, conn[e, a], s)


@wp.kernel
def maskf(m: wp.array(dtype=wp.vec3f), x: wp.array(dtype=wp.vec3f)):
    i = wp.tid()
    x[i] = wp.cw_mul(m[i], x[i])


@wp.kernel
def maskd(m: wp.array(dtype=wp.vec3f), x: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    x[i] = wp.cw_mul(wp.vec3d(m[i]), x[i])


@wp.kernel
def residual(r: wp.array(dtype=wp.vec3f), Ax: wp.array(dtype=wp.vec3f)):
    i = wp.tid()
    Ax[i] = r[i] - Ax[i]


@wp.kernel
def cheb(d: wp.array(dtype=wp.vec3f), r: wp.array(dtype=wp.vec3f), dinv: wp.array(dtype=wp.vec3f),
         a: wp.float32, b: wp.float32):
    i = wp.tid()
    d[i] = a * d[i] + b * wp.cw_mul(dinv[i], r[i])


@wp.kernel
def addf(x: wp.array(dtype=wp.vec3f), y: wp.array(dtype=wp.vec3f), s: wp.float32):
    i = wp.tid()
    y[i] = y[i] + s * x[i]


@wp.kernel
def csr(ptr: wp.array(dtype=wp.int32), idx: wp.array(dtype=wp.int32), w: wp.array(dtype=wp.float32),
        x: wp.array(dtype=wp.vec3f), y: wp.array(dtype=wp.vec3f)):
    i = wp.tid()
    s = wp.vec3f()
    for k in range(ptr[i], ptr[i + 1]):
        s = s + w[k] * x[idx[k]]
    y[i] = s


@wp.kernel
def dense(A: wp.array2d(dtype=wp.float32), x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    s = wp.float32(0.0)
    for j in range(A.shape[1]):
        s = s + A[i, j] * x[j]
    y[i] = s


@wp.kernel
def axpy2(a: wp.float64, p: wp.array(dtype=wp.vec3d), Ap: wp.array(dtype=wp.vec3d),
          u: wp.array(dtype=wp.vec3d), r: wp.array(dtype=wp.vec3d), rf: wp.array(dtype=wp.vec3f)):
    i = wp.tid()
    u[i] = u[i] + a * p[i]
    r[i] = r[i] - a * Ap[i]
    rf[i] = wp.vec3f(r[i])


@wp.kernel
def direction(z: wp.array(dtype=wp.vec3f), b: wp.float64, p: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    p[i] = wp.vec3d(z[i]) + b * p[i]


@wp.kernel
def widen(z: wp.array(dtype=wp.vec3f), zd: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    zd[i] = wp.vec3d(z[i])


wp.set_module_options({"max_unroll": 0})


class _G:
    pass


def _blocks(K):
    return K.reshape(-1, 8, 3, 8, 3).transpose(0, 1, 3, 2, 4).copy()


class GpuSolver(fea.Solver):
    dev = "cuda:0"

    def __init__(self, *a):
        super().__init__(*a)
        arr = lambda x, t: wp.array(np.ascontiguousarray(x), dtype=t, device=self.dev)
        self.arr, self.g = arr, []
        for i, L in enumerate(self.levels):
            G = _G()
            G.n, G.m = L.n, len(L.conn)
            G.conn = arr(L.conn, wp.int32)
            for k in "rxtdw":
                setattr(G, k, wp.zeros(L.n, dtype=wp.vec3f, device=self.dev))
            if i < len(self.levels) - 1:
                for k in "PR":
                    p, j, w = getattr(L, k)
                    setattr(G, k, [arr(p.astype(np.int32), wp.int32), arr(j.astype(np.int32), wp.int32), arr(w, wp.float32)])
            self.g.append(G)
        self.gfree = arr(self.free, wp.vec3f)
        self.gKf = arr(_blocks(self.KE32)[0], wp.mat33f)
        self.gKd = arr(_blocks(self.KE)[0], wp.mat33d)

    def set_E(self, E):
        super().set_E(E)
        self.gE, self.gEd = self.arr(self.E32, wp.float32), self.arr(self.E, wp.float64)
        for i, (L, G) in enumerate(zip(self.levels, self.g)):
            G.dinv = self.arr(L.dinv, wp.vec3f)
            if 0 < i < len(self.g) - 1:
                G.K = self.arr(_blocks(L.K), wp.mat33f)
        inv = fea.cho_solve(self.chol, np.eye(3 * self.levels[-1].n), check_finite=False)
        self.gInv = self.arr(inv.astype(np.float32), wp.float32)

    def _run(self, k, n, *a):
        wp.launch(k, dim=n, inputs=list(a), device=self.dev)

    def _gmul(self, i, u, f):
        G = self.g[i]
        f.zero_()
        if i == 0:
            self._run(apply0f, G.m, self.gKf, self.gE, G.conn, u, f)
            self._run(maskf, G.n, self.gfree, f)
        else:
            self._run(apply1, G.m, G.K, G.conn, u, f)

    def _gsmooth(self, i, zero):
        G, n = self.g[i], self.g[i].n
        hi = self.levels[i].lam
        lo = hi / 12
        th, de = (hi + lo) / 2, (hi - lo) / 2
        sg = th / de
        rho = 1 / sg
        if zero:
            wp.copy(G.t, G.r)
            G.x.zero_()
        else:
            self._gmul(i, G.x, G.t)
            self._run(residual, n, G.r, G.t)
        G.d.zero_()
        self._run(cheb, n, G.d, G.t, G.dinv, 0.0, 1 / th)
        self._run(addf, n, G.d, G.x, 1.0)
        for _ in range(fea.DEGREE - 1):
            self._gmul(i, G.d, G.w)
            self._run(addf, n, G.w, G.t, -1.0)
            rn = 1 / (2 * sg - rho)
            self._run(cheb, n, G.d, G.t, G.dinv, rn * rho, 2 * rn / de)
            rho = rn
            self._run(addf, n, G.d, G.x, 1.0)

    def _gcycle(self, i):
        G = self.g[i]
        if i == len(self.g) - 1:
            flat = lambda a: wp.array(ptr=a.ptr, shape=3 * G.n, dtype=wp.float32, device=self.dev, copy=False)
            self._run(dense, 3 * G.n, self.gInv, flat(G.r), flat(G.x))
            return
        self._gsmooth(i, True)
        self._gmul(i, G.x, G.t)
        self._run(residual, G.n, G.r, G.t)
        C = self.g[i + 1]
        self._run(csr, C.n, *G.R, G.t, C.r)
        self._gcycle(i + 1)
        self._run(csr, G.n, *G.P, C.x, G.t)
        if i == 0:
            self._run(maskf, G.n, self.gfree, G.t)
        self._run(addf, G.n, G.t, G.x, 1.0)
        self._gsmooth(i, False)

    def solve(self, f, u0=None, tol=1e-4, maxit=300):
        G, n = self.g[0], self.n
        f = f * self.free
        fn = float(np.linalg.norm(f))
        self.iters = 0
        if fn == 0:
            return np.zeros((n, 3))
        u = self.arr(np.zeros((n, 3)) if u0 is None else u0 * self.free, wp.vec3d)
        r, Ap, zd, p = self.arr(f, wp.vec3d), *(wp.zeros(n, dtype=wp.vec3d, device=self.dev) for _ in range(3))

        def mul(x):
            Ap.zero_()
            self._run(apply0d, G.m, self.gKd, self.gEd, G.conn, x, Ap)
            self._run(maskd, n, self.gfree, Ap)

        dot = lambda a, b: float(wp.utils.array_inner(a, b))
        mul(u)
        self._run(axpy2, n, 1.0, u, Ap, zd, r, G.r)  # r = f - K u  (zd is scratch)
        self.res, rz = np.sqrt(dot(r, r)) / fn, 0.0
        while self.res > tol and self.iters < maxit:
            self._gcycle(0)
            self._run(widen, n, G.x, zd)
            new = dot(r, zd)
            self._run(direction, n, G.x, new / rz if self.iters else 0.0, p)
            rz = new
            mul(p)
            self._run(axpy2, n, rz / dot(p, Ap), p, Ap, u, r, G.r)
            self.res = np.sqrt(dot(r, r)) / fn
            self.iters += 1
        return u.numpy()
