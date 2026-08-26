# Wear synthesis — `make_worn_stock()`

Synthetic worn tooling for the stock-recovery PoC. Goal: **same part at a glance**, with **mm-scale, non-uniform** material loss on **cubo/placa faces**, **Kanten**, and **corner chunks** — not a different geometry.

## Presets (`make_worn_stock(preset=…)`)

El desgaste prioriza el **cubo/placa** (80×40×28):

| Layer | What |
|-------|------|
| **Face wear** | Elipsoides en caras planas (±X, ±Y, top) — mordiscos 2–5 mm de profundidad |
| **Kanten** | Cápsulas en aristas vivas — boost ~1.4× en placa |
| **Micro-chips** | Motas pequeñas en placa (más) y shank (menos) |
| **Corner chunk** | Cluster irregular en **esquina superior del cubo** (±40, ±20, z=28) |

| Preset | Cubo | Shank |
|--------|------|-------|
| `kanten` | caras + Kanten + chunk esquina + chips | Kanten + 4 chips |
| `light` | caras suaves + Kanten | casi nada |
| `corner_stone` | chunk grande en esquina | mínimo |
| `mixed` | todo lo anterior | chips + Kanten |

El visor `CAD_COMPARE.html` embebe **los 4 presets** — botones para cambiar sin regenerar.

Export Isaac (`02_worn_stock.stl`):

```bash
python3 build_cad_compare.py --export-preset kanten
```

## Technique (v2)

| Step | What | Why |
|------|------|-----|
| 1 | Start from **boolean union** CAD + **subtract Bohrungen** (`make_original_tool`) | Single solid with real through-holes |
| 2 | **Face scallops** on outer plate faces | Visible wear on flat surfaces, not only edges |
| 3 | Detect **sharp edges** (face adjacency angle &lt; 150°) | Kanten = where real tools chip / round first |
| 4 | Subtract **capsule cutters** along each edge (0.2–1.1 mm, random) | Chamfer/fillet-like wear |
| 5 | Subtract **micro-spheres** on working zones | Patchy contact wear |
| 6 | **Corner stone** — blob cluster inward from top cubo vertex | Broken corner like real impact |
| 7 | **Protected zones** — no cutters | Junction shank↔plate, Bohrungen, mounting base |

Implementation: `pipeline.py` → `make_worn_stock()` using **manifold3d** booleans.

## Parameters

```python
WEAR_SEED = 42
WEAR_KANTEN_RADIUS_MM = (0.2, 1.1)
WEAR_CHIP_RADIUS_MM = (0.15, 0.55)
WEAR_MAX_EDGE_ANGLE_DEG = 150.0
# Face patches: ~1.8–5.5 mm deep, 6–20 mm wide (preset n_face_patches)
# Corner chunk: 18–22 blobs, scale 1.15–1.45
```

Stats written to `out/wear_synthesis.json` on each run.

## Protected zones

- **Junction:** `z < 30` and `r < 9.5` — shank must stay attached to plate  
- **Mounting base:** `z < 7`  
- **Bohrungen:** within `hole_radius + 2.5 mm`, `z < 22`

## Regenerate

```bash
cd 3dscanner/poc_stock_recovery
python3 pipeline.py              # STLs + plots
python3 build_cad_compare.py     # side-by-side HTML viewer
python3 build_reports.py         # all HTML reports
```

## Viewers

| File | Content |
|------|---------|
| `out/CAD_COMPARE.html` | **Original vs worn** STL side-by-side (embedded, `file://` safe) |
| `out/REPORT_PIPELINE.html` | Full pipeline report + link to compare viewer |
| `out/isaac_scan/VIEW_SETUP.html` | Isaac scan setup + worn STL description |

## Previous approach (deprecated)

Vertex displacement + noise on subdivided mesh — caused wavy faces and floating shank bugs. Replaced by edge-local boolean wear.

## Next steps (real data)

1. Import STEP from shop floor  
2. Same wear pipeline on high-res mesh  
3. Or fit wear from GOM scan (inverse displacement) for ground truth on real parts
