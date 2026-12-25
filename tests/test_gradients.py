"""Finite-difference checks of every gradient the optimiser relies on."""
import sys
sys.path.insert(0, ".")
import numpy as np
from topopt.fea import Solver, quad
from topopt.optimize import EMIN, Fields, stress_form, stress_term
rng = np.random.default_rng(0)
mask = np.ones((10, 5, 6), bool); mask[4:6, :2, :2] = False
passive = np.zeros_like(mask); passive[-1] = True
n = mask.sum()
for ex, am, sym in ((None, False, None), (None, True, None), (1, False, None), (None, False, {0: 9, 1: 5}), (1, False, {0: 7}), (None, True, {0: 8})):
    F = Fields(mask, passive, 2.5, ex, (2, True), am, sym)
    x, c, d = rng.uniform(.3, .7, n), rng.standard_normal(n), rng.standard_normal(n)
    F.forward(x, 4.0); g = F.backward(c) @ d; e = 1e-3
    fd = (F.forward(x + e * d, 4.0) - F.forward(x - e * d, 4.0)) @ c / 2 / e
    print("filter chain extrude=%s overhang=%s symmetry=%s" % (ex, am, sym), g, fd); assert abs(g / fd - 1) < .02
mat = dict(E=2450., nu=.37, sxy=37., sz=25.)
S = Solver(mask, 1.3, .37, lambda k: np.repeat((k[:, 0] == 0)[:, None], 3, 1))
B = S.Bc; form = B.T @ stress_form(S.D, mat, 2) @ B; unit = mat["E"] / 1.3 / mat["sxy"]; KE = S.KE * mat["E"]
f = np.zeros((S.n, 3)); f[S.nodes[:, 0] == 10, 2] = -1
def ev(rho, grad=False):
    S.set_E(mat["E"] * (EMIN + (1 - EMIN) * rho ** 3))
    U = {1: S.solve(f, tol=1e-11)}
    s2 = {1: np.sqrt(quad(form, S.conn, U[1], U[1])) * unit}
    pn, dS = stress_term(S, rho, s2, U, {}, form, unit, KE, .1, 1e-11)
    ce = quad(KE, S.conn, U[1], U[1])
    return pn, dS, (f * U[1]).sum(), -3 * rho ** 2 * ce
rho, d = rng.uniform(.3, .9, n), rng.standard_normal(n); e = 1e-5
p, dS, C, dC = ev(rho); a, b = ev(rho + e * d), ev(rho - e * d)
print("stress    ", dS @ d, (a[0] - b[0]) / 2 / e); assert abs(dS @ d / ((a[0] - b[0]) / 2 / e) - 1) < 1e-3
print("compliance", dC @ d, (a[2] - b[2]) / 2 / e); assert abs(dC @ d / ((a[2] - b[2]) / 2 / e) - 1) < 1e-3
print("ok")
