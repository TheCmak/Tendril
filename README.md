# Tendril

A topology optimizer for 3D printed parts.

Open a STEP file, mark what is held and what is loaded, and get back a lighter part you can 3D print. It runs entirely on your own machine, in the browser.

## Start

| | |
|---|---|
| **Windows** | Double-click `start.bat` |
| **CachyOS / Linux** | `./start.sh` |

The first start downloads Python 3.13 and the libraries into `.venv`, using [uv](https://docs.astral.sh/uv/), which the script installs if it is missing. The first optimization on each machine also compiles the solver, which takes a minute or two. To move the project, copy the folder without `.venv` and `data`.

An NVIDIA card is used automatically. Without one, or when a game has filled the video memory, it runs on the CPU, which is roughly 10 to 15 times slower.

## SpaceMouse

Plug it in and it connects by itself, in any browser. On Linux, allow access once with `./start.sh --spacemouse-setup`, then replug it. Speed and direction are under **SpaceMouse** in the view bar. If the page also scrolls or zooms by itself on Windows, disable the browser in the 3Dconnexion driver settings.

## Pages

1. **Viewer**: open and inspect the part.
2. **Setup**: pick fixtures, loads and faces to keep. **Symmetry** mirrors the optimized shape across X, Y and/or Z planes; loads and fixtures are not mirrored. **Mesh preview** shows the voxel mesh, held points and load totals the solver will use.
3. **Optimize**: goal, free form or extruded, material and printer settings, mesh size.
4. **Run**: live geometry, a timeline to scrub through every step, stress colors, and STEP/STL export.

## How far to trust the numbers

- The exported shape is analysed again on its own, and that is the safety factor you see. "Peak stress" is the 99.8th percentile by volume; the highest single point is listed too.
- The analysis is linear and static. It does **not** check buckling of thin struts, impact, fatigue, heat, or slow creep under constant load (PLA creeps noticeably). Use a higher safety factor where those matter.
- Layer strength is included through the build direction. SUNLU does not publish it for PLA+, so 70% of the in-layer strength is assumed.
- Fixtures are perfectly rigid. Real bolts and walls are not.
- Free-form STEP files are faceted solids. Extruded ones keep the original CAD faces.

## Known issues

This is early software. Check results yourself before relying on a part.

- STEP files with **overlapping** bodies are read wrongly: the shared region is treated as empty, with no warning. Merge the bodies in CAD first. Bodies that only touch are fine.
- The safety factor depends on mesh size. One test shape reported 2.10 and gave 1.95 to 2.44 on other meshes. Stress at sharp corners does not settle as the mesh gets finer.
- A run can stop slightly short of the target safety factor.
- Turning supports off reduces new steep overhangs but does not remove them all.
- The CPU workers setting is ignored, and layer height does not affect the result.
- Starting several runs at the same moment makes them overwrite each other.
- A zero load or zero layer strength fails with an unclear error.
- It is built for one person on one machine. There is no login and no upload limit, so do not expose it to a network.
- Linux and a physical SpaceMouse have not been tested yet.

## Tests

`.venv` Python, from this folder: `tests/test_gradients.py`, `tests/test_spacemouse.py`, `tests/bench_fea.py` (beam theory comparison), `tests/run_case.py w|s|c|ex|oh|cpu` (full runs), `tests/run_symmetry.py` (mirrored runs under a lopsided load).
