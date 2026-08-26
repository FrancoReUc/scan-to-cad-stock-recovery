# Scan-to-CAD Alignment Upgrade Plan

## What we already built

- Synthetic CAD-like tooling geometry with mounting holes (`Bohrungen`).
- Synthetic worn stock mesh that represents remaining material after wear.
- Synthetic scan point cloud with random rigid misalignment.
- Baseline two-stage alignment:
  - coarse from hole landmarks
  - fine by plain point-to-point ICP
- Basic placement search for a new part inside remaining stock while clearing holes.

## Limitations of the current baseline

- Fine registration uses plain ICP with equal weights for all regions.
- Worn/non-conforming regions can bias the rigid transform.
- No robust trimming of outliers in correspondences.
- Alignment quality is mostly reported as global RMSE, not split by datum vs surface.
- Coarse stage is not strict enough for symmetric datum configurations.

## What we are changing now

### 1) Datum-driven coarse registration

- Estimate scan hole centers from detected hole-axis points (synthetic proxy for
  cylinder fitting in real data).
- Match scan centers to CAD centers by trying all permutations and selecting the
  rigid transform with lowest residual.
- Use that transform as deterministic coarse initialization.

### 2) Robust fine registration (trimmed + weighted)

- Build correspondences from scan surface to CAD surface by nearest neighbors.
- Reject high-residual correspondences (trimmed ICP) to reduce wear bias.
- Add explicit datum correspondences (hole-axis points) with high weights.
- Solve weighted rigid transform each iteration (weighted Kabsch/SVD).

### 3) Better metrics and reports

- Report both:
  - datum RMSE (hole regions / axis points)
  - trimmed surface RMSE
- Keep baseline metrics and improved metrics side-by-side in `report.json`.

### 4) Real-data mapping

- Synthetic hole-axis points correspond to real cylinder fitting in GOM clouds.
- CAD hole-axis points correspond to exact axes extracted from STEP.
- The same robust weighted ICP loop is reused for scan-to-CAD alignment.

## Next phase after this upgrade

- Replace synthetic hole-axis extraction with real RANSAC cylinder detection.
- Add point-to-plane residuals (normals) for better local convergence.
- Add uncertainty/repeatability evaluation over multiple scan runs.
- Export aligned transforms and quality gates ready for NX/CAM handoff.
