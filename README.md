# Tendril

A topology optimizer for 3D printed parts.

Open a STEP file, mark what is held and what is loaded, and get back a lighter part you can 3D print. It runs entirely on your own machine, in the browser.

## Start

| | |
|---|---|
| **Windows** | Double-click `start.bat` |
| **CachyOS / Linux** | `./start.sh` |

The first start downloads Python 3.13 and the libraries into `.venv`, using [uv](https://docs.astral.sh/uv/), which the script installs if it is missing. The first optimization on each machine also compiles the solver, which takes a minute or two. To move the project, copy the folder without `.venv` and `data`.

An NVIDIA card is used automatically, and its solver is only installed where there is one. Without a card, or when a game has filled the video memory, everything runs on the CPU. For scale, a Draft run of the sample bracket takes about 25 seconds on an RTX 3080 Ti and about 80 seconds on a Ryzen 5 5600X. Use Draft for quick looks on a machine without a GPU.

## On another machine

Tendril has **no login**. It listens only on the machine it runs on, and should stay that way: put something that handles access and HTTPS in front of it, such as Tailscale Serve, and tell Tendril the name it will be reached by:

`./start.sh --no-browser --allow-host your-machine.your-tailnet.ts.net`

There is one part and one run at a time, shared by everyone who can open it. The SpaceMouse only works on the machine running Tendril.

## SpaceMouse

Plug it into the machine running Tendril and it connects by itself, in any browser. On Linux, allow access once with `./start.sh --spacemouse-setup`, then replug it. Speed and direction are under **SpaceMouse** in the view bar. If the page also scrolls or zooms by itself on Windows, disable the browser in the 3Dconnexion driver settings.

## Pages

1. **Viewer**: open and inspect the part.
2. **Setup**: pick fixtures, loads and faces to keep. **Symmetry** mirrors the optimized shape across X, Y and/or Z planes; loads and fixtures are not mirrored. **Mesh preview** shows the voxel mesh, held points and load totals the solver will use.
3. **Optimize**: goal, free form or extruded, material and printer settings, mesh size. The **Auto** mesh sizes voxels from your minimum thickness: 3 across it on a GPU, 2 on a CPU, up to 1.2M voxels. If a mesh is too coarse for that thickness, the app says so.
4. **Run**: live geometry, a timeline to scrub through every step, stress colors, and STEP/STL export.

## How far to trust the numbers

- The exported shape is analysed again on its own, on two mesh sizes. The safety factor you see is the lower one. Sharp inside corners never fully settle, whatever the mesh. "Peak stress" is the 99.8th percentile by volume; the highest single point is listed too.
- The analysis is linear and static. It does **not** check buckling of thin struts, impact, fatigue, heat, or slow creep under constant load (PLA creeps noticeably). Use a higher safety factor where those matter.
- Layer strength is included through the build direction. SUNLU does not publish it for PLA+, so 70% of the in-layer strength is assumed.
- Fixtures are perfectly rigid. Real bolts and walls are not.
- Free-form STEP files are faceted solids. Extruded ones keep the original CAD faces.

## Known issues

This is early software. Check results yourself before relying on a part.

- With supports off, some new overhangs past 45° remain under faces you asked to keep. Check the slicer preview.
- Minimum thickness is a strong target, not a hard limit. On the sample bracket about 1% of the strut material came out thinner than a 2.5 mm setting, and 7% thinner than a 4 mm one. Check thin spots in the slicer.
- On a CPU, extruded shapes and setups with several load cases are slow: one such Auto run of the sample bracket took over 6 minutes on a Ryzen 5 5600X.
- Layer height is only checked against the nozzle size. It does not change the result.
- Runs are not exactly repeatable on a GPU: rounding differences can change the final weight by several percent.
- Pillow, an indirect dependency, has an open advisory (CVE-2026-137940) with no fixed version yet. Tendril never opens image files.
- Linux and a physical SpaceMouse have not been tested yet.

## Tests

`.venv` Python, from this folder: `tests/test_gradients.py`, `tests/test_spacemouse.py`, `tests/test_regressions.py`, `tests/test_server.py`, `tests/bench_fea.py` (beam theory comparison), `tests/run_case.py w|s|c|ex|oh|cpu` (full runs), `tests/run_symmetry.py` (mirrored runs under a lopsided load).

## License

MIT, see [LICENSE](LICENSE). The bundled three.js (MIT) and IBM Plex Sans (OFL) keep their own licenses in `topopt/static/vendor`.
