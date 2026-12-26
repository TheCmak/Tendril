"""Bugs that must not come back: multi-body files, bad input, missed targets, worker threads."""
import copy, multiprocessing as mp, sys, tempfile
from pathlib import Path
sys.path[:0] = [".", "tests"]
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from topopt import cad, optimize, voxel
from topopt.geometry import Part
from run_case import cfg, setup

TMP = Path(tempfile.mkdtemp())
box = lambda a, b: BRepPrimAPI_MakeBox(gp_Pnt(*map(float, a)), gp_Pnt(*map(float, b))).Solid()


def bodies():
    for name, want, s in (("touching", 32000, (box((0, 0, 0), (40, 20, 20)), box((40, 0, 0), (80, 20, 20)))),
                          ("overlapping", 32000, (box((0, 0, 0), (50, 20, 20)), box((30, 0, 0), (80, 20, 20)))),
                          ("nested", 32000, (box((0, 0, 0), (80, 20, 20)), box((20, 5, 5), (40, 15, 15)))),
                          ("apart", 64000, (box((0, 0, 0), (80, 20, 20)), box((0, 40, 0), (80, 60, 20))))):
        f = TMP / f"{name}.step"
        cad.write_step(cad._compound(s), f)
        p = Part(f)
        g = voxel.Grid(p, 40000)
        assert p.n_solids == 2 and abs(p.volume / want - 1) < 1e-3 and abs(g.mask.sum() * g.h ** 3 / want - 1) < .02, name


def bad_input(p):
    def bad(change, word):
        s, c = copy.deepcopy(setup), copy.deepcopy(cfg())
        change(s, c)
        try:
            optimize.run(p, s, c, lambda e: 0, lambda *a: 0, lambda: 0, TMP)
        except ValueError as e:
            assert word in str(e), (word, str(e))
        else:
            raise AssertionError("accepted: " + word)
    bad(lambda s, c: s["loads"][0].update(value=0), "zero")
    bad(lambda s, c: s["loads"][0].update(direction=[0, 0, 0]), "direction")
    bad(lambda s, c: s["loads"][0].update(faces=[99]), "not in this part")
    bad(lambda s, c: s["loads"][0].update(faces=[5]), "held by a fixture")
    bad(lambda s, c: c["printer"]["material"].update(sz=0), "between layers")
    bad(lambda s, c: c["printer"]["material"].update(nu=.5), "Poisson")
    bad(lambda s, c: c.update(sf=float("nan")), "Safety factor")
    bad(lambda s, c: c.pop("goal"), "malformed")
    bad(lambda s, c: s["loads"][0].update(value="5"), "not valid")
    bad(lambda s, c: s["loads"][0].update(origin=[0, None, 0]), "Centre")
    bad(lambda s, c: c["printer"].update(nozzle=1e308), "Nozzle")
    bad(lambda s, c: c["printer"].pop("supports"), "malformed")


def target(p):
    """A sideways load used to stop at 1.975 of 2; extruded shapes used to repeat the same weight."""
    s = copy.deepcopy(setup)
    s["loads"].append(dict(name="S", type="force", faces=[8], value=120, direction=[0, 1, 0], case=1, keep=0))
    for name, st, c in (("sideways", s, cfg()), ("extruded", setup, cfg(mode="extrude"))):
        ev = []
        optimize.run(p, st, c, ev.append, lambda *a: 0, lambda: 0, TMP)
        d = ev[-1]
        print(name, "sf", d["sf"], d["sf_range"], "mass", d["mass"])
        assert d["ok"] and d["sf"] == d["sf_range"][0] >= 2 and len(d["sf_range"]) == 2


def auto_mesh(p):
    """Auto must fit the minimum thickness, follow the hardware and say so when it cannot."""
    real, plan = optimize.find_device, lambda q=p, **k: optimize.mesh_plan(q, cfg(resolution="auto", **k))
    try:
        for dev, across in (("gpu", 3), ("cpu", 2), ("cpu_busy", 2)):
            optimize.find_device = lambda d, n, dev=dev: dev
            r = plan()
            assert r["device"] == dev and r["feature"] / r["h"] >= across - 1e-6 and not r["coarse"], (dev, r)
            g = optimize.make_grid(p, cfg(resolution="auto"))
            assert g.h <= r["h"] * (1 + 1e-9), (g.h, r)
        # room on the card for the coarser mesh only
        optimize.find_device = lambda d, n: "gpu" if n < 150_000 else "cpu_busy"
        r = plan()
        assert r["device"] == "gpu" and 2 <= r["feature"] / r["h"] < 3, r
        optimize.find_device = lambda d, n: "cpu"
        f = TMP / "big.step"
        cad.write_step(box((0, 0, 0), (250, 250, 200)), f)
        r = plan(Part(f))
        assert r["coarse"] and r["voxels"] <= 1_200_001, r
        assert optimize.mesh_plan(p, cfg())["coarse"]   # draft on the sample
    finally:
        optimize.find_device = real


def _threads(q):
    from topopt import worker
    seen = []
    real = optimize.run
    optimize.run = lambda *a: seen.append(__import__("numba").get_num_threads())
    worker.main("samples/wall_bracket.step", {}, dict(threads=2), str(TMP), q, mp.Value("i", 0))
    optimize.run = real
    q.put(seen)


if __name__ == "__main__":
    bodies()
    P = Part("samples/wall_bracket.step")
    bad_input(P)
    auto_mesh(P)
    q = mp.get_context("spawn").Queue()
    pr = mp.get_context("spawn").Process(target=_threads, args=(q,))
    pr.start()
    got = q.get(timeout=60)
    pr.join()
    assert got == [2], got
    target(P)
    print("ok")
