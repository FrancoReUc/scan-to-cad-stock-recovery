# Scan-to-CAD Stock Recovery

**Recover usable manufacturing stock from worn tooling** by combining nominal CAD geometry with a real 3D scan of what metal is still left.

Built as a research proof of concept.

---

## The problem

A worn tool or fixture still holds value as scrap — but only if you know **exactly how much material remains** and where mounting features still hold.

This pipeline answers:

1. **Where is the scan relative to the CAD?** (alignment)
2. **What envelope of material still exists?** (worn stock)
3. **Can a new part fit inside that scrap** without colliding with mounting holes?

```
   Nominal CAD                    3D scan (worn)
   + Bohrungen datums             + noisy point cloud
            \                         /
             \   datum-first align  /
              v                     v
         ┌─────────────────────────────┐
         │  Worn envelope in CAD frame │
         │  → placement search         │
         └─────────────────────────────┘
```

---

## What’s in this repo

| Component | Description |
|-----------|-------------|
| **`pipeline.py`** | CAD geometry, synthetic wear, alignment, placement search |
| **`build_cad_compare.py`** | Generates worn STLs + a local HTML compare viewer |
| **`run_synthetic_loop.py`** | End-to-end benchmark with synthetic scan + metrics |
| **`isaac_scan_worn.py`** | 360° depth scan in Isaac Sim (optional) |
| **`WEAR_SYNTHESIS.md`** | How worn stock is synthesised (Kanten, faces, holes) |
| **`ISAAC_SCAN.md`** | Isaac Sim scan setup |
| **`out/*.stl`** | Demo artefacts (original CAD, worn stock, Bohrungen) |

> **Note:** Rich HTML viewers and pipeline reports are **generated locally** and are **not** part of this repository. Clone the code, run the scripts, and build them on your machine if needed.

---

## Quick start

```bash
pip install -r requirements.txt

# Run full synthetic demo (STLs, metrics, plots)
python3 pipeline.py

# Regenerate worn variants + local compare viewer
python3 build_cad_compare.py
# → opens out/CAD_COMPARE.html locally (gitignored)
```

**Requirements:** Python 3.10+, `numpy`, `scipy`, `trimesh`, `matplotlib`, **`manifold3d`** (boolean geometry).

---

## CAD model

Stand-in tooling geometry:

- **Plate** 80 × 40 × 28 mm with **4 real through-holes** (Bohrungen) — boolean cut, not fake overlays
- **Shank** Ø16 mm welded to the plate
- Asymmetric hole pattern breaks 180° alignment ambiguity

Mounting holes stay **datum features**: alignment trusts them even when functional faces are worn.

---

## Wear synthesis

`make_worn_stock(preset=…)` produces realistic **same-part** wear — not a different shape.

| Preset | Character |
|--------|-----------|
| `kanten` | Default — plate faces, Kanten, corner chunk, partial hole wear |
| `light` | Subtle face + edge wear |
| `corner_stone` | Large irregular corner break |
| `mixed` | Everything combined |

Features:

- Face scallops on outer plate surfaces
- Patchy Kanten (not every edge)
- Asymmetric hole rim wear (partial arcs — **not** uniform rings)
- Protected zones: hole axis, shank junction, mounting base

See [`WEAR_SYNTHESIS.md`](WEAR_SYNTHESIS.md) for parameters and presets.

---

## Alignment

Synthetic and real scans are registered to CAD in three stages:

1. **Coarse** — Bohrungen center matching (all permutations tested)
2. **Robust ICP** — trimmed surface correspondences + heavy datum weight on holes
3. **Refine** — point-to-plane ICP on a trusted height band

Metrics: surface RMSE, hole-axis RMSE, pose error (synthetic ground truth).

Details: [`ALIGNMENT_UPGRADE_PLAN.md`](ALIGNMENT_UPGRADE_PLAN.md)

---

## Project structure

```
├── pipeline.py                 # core geometry + alignment
├── build_cad_compare.py        # STL export + local viewer build
├── build_reports.py            # local HTML reports (templates stay local)
├── run_synthetic_loop.py       # benchmark loop
├── isaac_scan_worn.py          # Isaac Sim scanner
├── benchmark_wear_mask.py      # wear-region experiments
├── requirements.txt
├── WEAR_SYNTHESIS.md
├── ISAAC_SCAN.md
├── EN_PALABRAS_SIMPLES.md      # plain-language overview (ES)
└── out/                        # generated STLs & JSON (partially tracked)
```

---

## Author

**Franco Requejo**  

---

## License

