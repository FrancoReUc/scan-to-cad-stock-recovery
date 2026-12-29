# Scan-to-CAD Stock Recovery

Personal project — I'm interested in what happens when you take **nominal CAD**, scan a **worn real part**, and try to figure out what you can still make from the leftover stock.

![Nominal CAD, worn part, Isaac Sim scan frames and point cloud](docs/scan_to_cad.gif)

---

## Status: work in progress

| Part | State |
|------|-------|
| Synthetic wear on a parametric part | works |
| Isaac Sim 360° scan to point cloud | works |
| STL from the scan | goal, not achieved yet |
| Alignment of the scan to the nominal CAD | experimental, not working reliably yet |
| Placing a new part inside the worn stock | experimental, not working reliably yet |

The sections below describe the intended pipeline, including the parts that are not finished.

---

## How it works

```
  1. CAD (perfect geometry + mounting holes)
           │
  2. Worn STL  ← synthetic wear OR real scan input
           │
  3. Isaac Sim → 360° depth scan → point cloud
           │
  4. Align cloud ↔ CAD  (holes as datums + ICP)
           │
  5. Search: does a new part still fit inside the scrap?
```

**Step by step**

1. **CAD** — parametric tooling stand-in: plate + shank + 4 through-holes (Bohrungen). Holes are real boolean cuts in the mesh.

2. **Worn stock** — same geometry with synthetic wear (face scallops, chipped edges, partial hole damage). Presets in `make_worn_stock()`.

3. **Scan with Isaac Sim** — this is the core of the capture side. `isaac_scan_worn.py` loads the worn STL into Isaac Sim, spins ~280 camera views around the part (plus a flipped pass for the underside), fuses depth frames into a dense point cloud with realistic noise and dropout.

4. **Align scan → CAD** — mounting holes anchor the registration even when faces are worn. Coarse match on hole centers, then robust trimmed ICP, then point-to-plane refine.

5. **Placement** — brute-search poses for a candidate part that sits inside the worn envelope and clears the hole volumes.

---

## Isaac Sim scanning

The pipeline is built around **Isaac Sim as the scanner**, not a hand-wavy “pretend we have a cloud”.

| What | Detail |
|------|--------|
| Script | `isaac_scan_worn.py` |
| Input | `out/02_worn_stock.stl` |
| Output | `out/isaac_scan/worn_isaac_scan.ply` (+ `.asc`) |
| Views | ~280 captures, multi-elevation orbit |
| Flip pass | part rotated 180° to scan the bottom face |
| Realism | Gaussian noise, random dropout, depth holes, outliers |
| Loop | `run_synthetic_loop.py` chains scan → align → metrics (experimental) |

Run inside the Isaac Sim container:

```bash
/isaac-sim/python.sh isaac_scan_worn.py
```

Full loop (wear → scan → align → report):

```bash
python3 run_synthetic_loop.py
```

---

## Quick start (geometry + wear only)

```bash
pip install -r requirements.txt

python3 pipeline.py              # STLs + alignment demo
python3 build_cad_compare.py     # worn variants + CAD_COMPARE.html viewer
```

Open the side-by-side viewer (English, in-repo):

- [`CAD_COMPARE.html`](CAD_COMPARE.html) — original vs worn, synced orbit, wear presets


**Requirements:** Python 3.10+, `numpy`, `scipy`, `trimesh`, `matplotlib`, `manifold3d`  
**For scanning:** NVIDIA Isaac Sim

---

## Wear presets

| Preset | What you get |
|--------|--------------|
| `kanten` | Default — faces, edges, corner chunk, partial hole wear |
| `light` | Subtle |
| `corner_stone` | Big corner break |
| `mixed` | All of the above |

Details → [`WEAR_SYNTHESIS.md`](WEAR_SYNTHESIS.md)

---

## Repo layout

```
pipeline.py              # CAD, wear, alignment, placement
isaac_scan_worn.py       # Isaac Sim 360° scanner  ← main scan path
run_synthetic_loop.py    # wear → Isaac scan → align → metrics
build_cad_compare.py     # STL export + local viewer
WEAR_SYNTHESIS.md        # wear model
out/                     # STLs + scan output (partially tracked)
```

HTML viewers and reports are generated locally and gitignored.

---

## License

MIT. See [LICENSE](LICENSE).

**Keywords:** scan-to-CAD, 3D scanning, point cloud registration, ICP, reverse
engineering, worn tooling, remanufacturing, stock recovery, Isaac Sim,
synthetic data, CAD, manufacturing.
