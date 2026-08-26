# Stock Recovery PoC — CAD, wear synthesis & 3D scan alignment

Proof of concept for **recovering new parts from worn tooling stock**.

Given a nominal CAD (with mounting **Bohrungen**) and a 3D scan of the worn envelope, the pipeline aligns scan → CAD using hole datums and estimates where a new part still fits inside the scrap.

```
  CAD (nominal + holes)          Scan (worn surface)
         │                                │
         └──────── datum alignment ───────┘
                         │
              place new Teil ⊂ scrap
              clear of Bohrungen
```

## What this repo does

| Stage | Script | Output |
|-------|--------|--------|
| CAD + worn STLs | `pipeline.py`, `build_cad_compare.py` | `out/01_original_cad.stl`, `out/02_worn_stock.stl` |
| Wear presets viewer | `build_cad_compare.py` | `out/CAD_COMPARE.html` |
| Synthetic scan loop | `run_synthetic_loop.py` | alignment metrics, clouds |
| Isaac Sim scan | `isaac_scan_worn.py` | dense point cloud (see `ISAAC_SCAN.md`) |
| Reports | `build_reports.py` | HTML reports in `out/` |

## Quick start

```bash
cd poc_stock_recovery
pip install numpy scipy trimesh matplotlib manifold3d

# Full pipeline demo
python3 pipeline.py

# Regenerate CAD vs worn viewer (4 wear presets embedded)
python3 build_cad_compare.py

# Open locally
xdg-open out/CAD_COMPARE.html
```

## Wear synthesis

Synthetic worn stock stays **the same part** at a glance — not a different geometry.

- **Real through-holes** (boolean cut, not overlay)
- **Plate wear** — face scallops, Kanten, corner chunk
- **Hole wear** — partial asymmetric arcs (not uniform rings)
- **Protected** — hole axis, shank junction, mounting base

Presets: `kanten`, `light`, `corner_stone`, `mixed`

Details → [`WEAR_SYNTHESIS.md`](WEAR_SYNTHESIS.md)  
Plain-language overview (ES) → [`EN_PALABRAS_SIMPLES.md`](EN_PALABRAS_SIMPLES.md)

## Alignment approach

1. Coarse alignment from **Bohrungen centers** (permutation over 4 holes)
2. Robust trimmed ICP with heavy datum weight
3. Point-to-plane refinement on trusted band

Upgrade notes → [`ALIGNMENT_UPGRADE_PLAN.md`](ALIGNMENT_UPGRADE_PLAN.md)

## Project layout

```
poc_stock_recovery/
├── pipeline.py              # geometry, wear, alignment, placement
├── build_cad_compare.py     # side-by-side HTML viewer
├── build_reports.py         # report HTML generation
├── run_synthetic_loop.py    # end-to-end synthetic benchmark
├── isaac_scan_worn.py       # Isaac Sim 360° scan
├── WEAR_SYNTHESIS.md
├── ISAAC_SCAN.md
└── out/                     # generated (partially gitignored)
```

## Dependencies

- **Python 3.10+**
- `numpy`, `scipy`, `trimesh`, `matplotlib`
- **`manifold3d`** — boolean wear & hole cutting
- Isaac Sim (optional) — realistic depth scan

## Author

Franco Requejo  
Abteilung Automatisierte Fertigungsplanung

## License

