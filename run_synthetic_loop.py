#!/usr/bin/env python3
"""
Closed synthetic eval loop (host-side orchestrator):

  1) Generate original CAD + worn STL (known geometry / GT)
  2) Isaac Sim 360° depth scan of worn → dense cloud (GOM-like)
  3) Align Isaac cloud ↔ CAD (wear-masked + datum)
  4) Report metrics vs known centering / optional random pose

Usage (from host):
  python3 run_synthetic_loop.py
  python3 run_synthetic_loop.py --skip-gen --skip-scan   # align only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pipeline import (
    OUT,
    apply_T,
    cad_hole_centers,
    cad_hole_landmarks,
    estimate_normals,
    evaluate_alignment,
    make_candidate_part,
    make_original_tool,
    make_worn_stock,
    random_rigid,
    sample_cloud,
    sample_hole_axis_points,
    search_placements,
    transform_error_mm_deg,
)
from benchmark_wear_mask import align_wear_masked


ROOT = Path(__file__).resolve().parent
ISAAC_OUT = OUT / "isaac_scan"
CONTAINER = "isaac-sim"
ISAAC_PY = "/isaac-sim/python.sh"
SCAN_SCRIPT = str(ROOT / "isaac_scan_worn.py")


def load_ply_xyz(path: Path) -> np.ndarray:
    pts = []
    with path.open() as f:
        header = True
        n = 0
        for line in f:
            if header:
                if line.startswith("element vertex"):
                    n = int(line.split()[-1])
                if line.strip() == "end_header":
                    header = False
                continue
            parts = line.split()
            if len(parts) >= 3:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            if n and len(pts) >= n:
                break
    return np.asarray(pts, dtype=np.float64)


def load_asc(path: Path) -> np.ndarray:
    pts = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", ";").split(";")
            if len(parts) >= 3:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.asarray(pts, dtype=np.float64)


def step_generate() -> dict:
    print("\n=== [1/4] Generate CAD + worn STL ===")
    original, original_vol, hole_meshes = make_original_tool()
    worn, worn_vol = make_worn_stock()
    candidate = make_candidate_part()
    OUT.mkdir(parents=True, exist_ok=True)
    original.export(OUT / "01_original_cad.stl")
    worn.export(OUT / "02_worn_stock.stl")
    candidate.export(OUT / "03_candidate_part.stl")
    import trimesh

    trimesh.util.concatenate(hole_meshes).export(OUT / "05_bohrungen_cad.stl")
    info = {
        "original_vol_mm3": float(original_vol),
        "worn_vol_mm3": float(worn_vol),
        "wear_pct": float(100.0 * (1.0 - worn_vol / original_vol)),
        "stl_worn": str(OUT / "02_worn_stock.stl"),
        "stl_cad": str(OUT / "01_original_cad.stl"),
    }
    print(f"  worn −{info['wear_pct']:.1f}% volume vs CAD")
    print(f"  → {info['stl_worn']}")
    return info


def step_isaac_scan(timeout_s: int = 900) -> dict:
    print("\n=== [2/4] Isaac Sim 360° scan ===")
    ISAAC_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker",
        "exec",
        CONTAINER,
        ISAAC_PY,
        SCAN_SCRIPT,
        "--target-views",
        "280",
        "--resolution",
        "640",
        "--voxel-mm",
        "0.20",
        "--max-points",
        "280000",
        "--noise-mm",
        "0.045",
        "--dropout",
        "0.06",
        "--depth-holes",
        "18",
        "--patch-radius-mm",
        "0.35,1.2",
        "--fixture-mm",
        "4.0",
        "--flip-pass",
        "--stl",
        str(OUT / "02_worn_stock.stl"),
        "--out-dir",
        str(ISAAC_OUT),
    ]
    print("  " + " ".join(cmd[-12:]))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    log_tail = (proc.stdout or "")[-4000:] + "\n" + (proc.stderr or "")[-2000:]
    (ISAAC_OUT / "loop_scan_stdout.txt").write_text(log_tail)
    if proc.returncode != 0:
        print(log_tail[-1500:])
        raise RuntimeError(f"Isaac scan failed (exit {proc.returncode})")
    report_path = ISAAC_OUT / "isaac_scan_report.json"
    if not report_path.exists():
        raise RuntimeError("isaac_scan_report.json missing")
    report = json.loads(report_path.read_text())
    print(
        f"  points={report.get('n_points_mm')}  "
        f"views_ok={report.get('coverage', {}).get('views_nonzero')}/"
        f"{report.get('coverage', {}).get('views_total')}  "
        f"vs GOM≈{report.get('density_vs_gom_pct')}%  "
        f"({time.time()-t0:.0f}s)"
    )
    return report


def centering_to_T(centering: dict) -> np.ndarray:
    """T such that p_isaac = T @ p_cad (homogeneous apply_T convention)."""
    cx, cy = centering["center_xy_mm"]
    zmin = centering["zmin_mm"]
    T = np.eye(4)
    T[0, 3] = -float(cx)
    T[1, 3] = -float(cy)
    T[2, 3] = -float(zmin)
    return T


def step_align(misalign: bool = True, seed: int = 42) -> dict:
    print("\n=== [3/4] Align Isaac cloud → CAD ===")
    ply = ISAAC_OUT / "worn_isaac_scan.ply"
    asc = ISAAC_OUT / "worn_isaac_scan.asc"
    if ply.exists() and ply.stat().st_size > 1000:
        cloud_isaac = load_ply_xyz(ply)
    else:
        cloud_isaac = load_asc(asc)
    print(f"  loaded scan: {len(cloud_isaac)} points")

    centering = json.loads((ISAAC_OUT / "centering_mm.json").read_text())
    T_cad_to_isaac = centering_to_T(centering)

    original, _, _ = make_original_tool()
    worn, _ = make_worn_stock()
    cad_surface = sample_cloud(original, 14000)
    cad_normals = estimate_normals(cad_surface, k=24)
    cad_holes = cad_hole_landmarks()

    # Hole axes in CAD → Isaac frame (GT landmarks for this synthetic scan)
    holes_cad = sample_hole_axis_points()
    holes_isaac = apply_T(holes_cad, T_cad_to_isaac)

    # Optional unknown scan frame (realistic)
    if misalign:
        rng = np.random.default_rng(seed)
        # local random_rigid uses global RNG — set via seed on pipeline RNG if available
        T_unknown = random_rigid()
        # stabilize with fixed seed by re-rolling until we use ours:
        T_unknown = np.eye(4)
        ang = float(rng.uniform(-25, 25) * np.pi / 180)
        c, s = np.cos(ang), np.sin(ang)
        T_unknown[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        T_unknown[:3, 3] = rng.uniform(-8, 8, size=3)
        cloud_scan = apply_T(cloud_isaac, T_unknown)
        holes_scan = apply_T(holes_isaac, T_unknown)
        T_gt = np.linalg.inv(T_cad_to_isaac) @ np.linalg.inv(T_unknown)
    else:
        T_unknown = np.eye(4)
        cloud_scan = cloud_isaac
        holes_scan = holes_isaac
        T_gt = np.linalg.inv(T_cad_to_isaac)

    # Subsample huge clouds for ICP speed
    if len(cloud_scan) > 40_000:
        idx = np.random.default_rng(0).choice(len(cloud_scan), 40_000, replace=False)
        cloud_fit = cloud_scan[idx]
    else:
        cloud_fit = cloud_scan

    T_align, mask_info = align_wear_masked(
        cloud_fit, holes_scan, cad_surface, cad_normals, cad_holes, wear_threshold_mm=1.2
    )
    cloud_al = apply_T(cloud_fit, T_align)
    holes_al = apply_T(holes_scan, T_align)
    surf_rmse, datum_rmse = evaluate_alignment(cloud_al, holes_al, cad_surface, cad_holes)
    t_err, r_err = transform_error_mm_deg(T_align, T_gt)

    # Placement on worn stock (mesh, not cloud) — still useful sanity check
    candidate = make_candidate_part()
    hits = search_placements(candidate, worn)
    placed_n = len(hits)

    from pipeline import save_cloud_ply

    save_cloud_ply(ISAAC_OUT / "cloud_isaac_aligned.ply", cloud_al)
    save_cloud_ply(ISAAC_OUT / "cloud_isaac_misaligned.ply", cloud_fit)

    result = {
        "n_scan_points": int(len(cloud_isaac)),
        "n_fit_points": int(len(cloud_fit)),
        "surface_rmse_mm": float(surf_rmse),
        "datum_rmse_mm": float(datum_rmse),
        "pose_translation_error_mm": float(t_err),
        "pose_rotation_error_deg": float(r_err),
        "frac_kept_wear_mask": float(mask_info.get("frac_kept", mask_info.get("keep_frac", -1))),
        "mask_info": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in mask_info.items() if k != "T"},
        "feasible_placements": int(placed_n),
        "misalign_applied": bool(misalign),
        "success": bool(r_err < 30.0 and datum_rmse < 2.0),
    }
    print(
        f"  datum={datum_rmse:.3f} mm  surface={surf_rmse:.3f} mm  "
        f"pose={t_err:.3f} mm / {r_err:.2f}°  ok={result['success']}"
    )
    return result


def step_report(gen: dict, scan: dict, align: dict) -> Path:
    print("\n=== [4/4] Write report ===")
    report = {
        "plain_spanish": {
            "loop": (
                "Generamos CAD + pieza gastada → Isaac la escanea a 360° → "
                "alineamos la nube al CAD (ignorando desgaste) → medimos error "
                "porque conocemos la verdad sintética."
            ),
            "objetivo_nube": (
                f"El GOM de tu jefe tiene ~268k puntos. Este scan Isaac tiene "
                f"{align.get('n_scan_points', scan.get('n_points_mm'))} puntos "
                f"(~{scan.get('density_vs_gom_pct', '?')}% del conteo GOM)."
            ),
        },
        "generate": gen,
        "isaac_scan": {
            "n_points_mm": scan.get("n_points_mm"),
            "density_vs_gom_pct": scan.get("density_vs_gom_pct"),
            "coverage": scan.get("coverage"),
            "bbox_mm": scan.get("bbox_mm"),
        },
        "alignment": align,
        "outputs": {
            "ply": str(ISAAC_OUT / "worn_isaac_scan.ply"),
            "asc": str(ISAAC_OUT / "worn_isaac_scan.asc"),
            "aligned_ply": str(ISAAC_OUT / "cloud_isaac_aligned.ply"),
            "scan_report": str(ISAAC_OUT / "isaac_scan_report.json"),
        },
    }
    path = ISAAC_OUT / "synthetic_loop_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"  → {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-scan", action="store_true")
    ap.add_argument("--no-misalign", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    print("=== Synthetic stock-recovery loop (Isaac 360 → align → metrics) ===")
    gen = {}
    if not args.skip_gen:
        gen = step_generate()
    else:
        gen = {"skipped": True, "stl_worn": str(OUT / "02_worn_stock.stl")}

    if not args.skip_scan:
        scan = step_isaac_scan(timeout_s=args.timeout)
    else:
        scan = json.loads((ISAAC_OUT / "isaac_scan_report.json").read_text())

    align = step_align(misalign=not args.no_misalign)
    step_report(gen, scan, align)
    # Refresh self-contained HTML (file:// safe)
    try:
        import build_reports

        build_reports.main()
    except Exception as e:
        print(f"  (build_reports skip: {e})")

    print("\n--- LISTO ---")
    print(
        f"Nube: {align['n_scan_points']} pts | "
        f"datum {align['datum_rmse_mm']:.3f} mm | "
        f"pose {align['pose_translation_error_mm']:.3f} mm / "
        f"{align['pose_rotation_error_deg']:.2f}° | "
        f"success={align['success']}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
