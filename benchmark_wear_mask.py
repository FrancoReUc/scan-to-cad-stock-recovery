#!/usr/bin/env python3
"""
Wear-masked alignment + multi-seed benchmark.

Idea in plain words
-------------------
The worn face of the tool does NOT match the CAD anymore.
If we force those points into the fit, they *pull* the alignment wrong.
So we:
  1) rough-align using mounting holes (Bohrungen) — still trustworthy
  2) measure which scan points sit far from the CAD → mark them as "wear"
  3) refine alignment using ONLY non-wear points + hole points
  4) repeat with many random misalignments to see mean / std of error
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Reuse geometry + core solvers from the main pipeline
from pipeline import (
    OUT,
    RNG,
    apply_T,
    cad_hole_centers,
    cad_hole_landmarks,
    estimate_hole_centers,
    estimate_normals,
    evaluate_alignment,
    best_center_permutation_transform,
    icp_point_to_plane,
    make_original_tool,
    make_worn_stock,
    random_rigid,
    sample_cloud,
    sample_hole_axis_points,
    transform_error_mm_deg,
)


def wear_mask(
    cloud_approx_aligned: np.ndarray,
    cad_surface: np.ndarray,
    threshold_mm: float = 1.2,
) -> np.ndarray:
    """
    True = KEEP (trustworthy). False = wear / outlier (exclude from fine fit).

    After a rough pose, points that are still far from CAD are likely worn
    (or noise). We throw them out of the fine alignment.
    """
    d, _ = cKDTree(cad_surface).query(cloud_approx_aligned, k=1)
    return d <= threshold_mm


def align_wear_masked(
    cloud_scan: np.ndarray,
    holes_scan: np.ndarray,
    cad_surface: np.ndarray,
    cad_normals: np.ndarray,
    cad_holes: np.ndarray,
    wear_threshold_mm: float = 1.2,
) -> tuple[np.ndarray, dict]:
    import itertools
    from pipeline import rigid_transform_weighted

    # --- Stage A: try ALL hole-center matchings; pick the one with most "healthy" points ---
    cad_centers = cad_hole_centers()
    scan_centers = estimate_hole_centers(holes_scan, k=len(cad_centers))
    tree = cKDTree(cad_surface)

    best_T = np.eye(4)
    best_keep = None
    best_score = -1.0
    for perm in itertools.permutations(range(len(cad_centers))):
        dst = cad_centers[list(perm)]
        T = rigid_transform_weighted(scan_centers, dst, np.ones(len(scan_centers)))
        approx = apply_T(cloud_scan, T)
        d, _ = tree.query(approx, k=1)
        keep = d <= wear_threshold_mm
        # score: many close points + low median residual on those points
        n_keep = int(keep.sum())
        if n_keep < 50:
            continue
        med = float(np.median(d[keep]))
        score = n_keep - 200.0 * med
        if score > best_score:
            best_score = score
            best_T = T
            best_keep = keep

    if best_keep is None:
        # absolute fallback
        T_coarse = best_center_permutation_transform(
            scan_centers, cad_centers, cloud_scan=cloud_scan, cad_surface=cad_surface
        )
        approx = apply_T(cloud_scan, T_coarse)
        best_keep = wear_mask(approx, cad_surface, threshold_mm=wear_threshold_mm)
        best_T = T_coarse

    T_coarse = best_T
    keep = best_keep
    n_keep = int(keep.sum())
    if n_keep < 400:
        approx = apply_T(cloud_scan, T_coarse)
        d, _ = tree.query(approx, k=1)
        keep = d <= np.percentile(d, 50)
        n_keep = int(keep.sum())

    # --- Stage B: point-to-plane ONLY on trusted (non-wear) surface points ---
    T_fine, p2p_rmse = icp_point_to_plane(
        cloud_scan[keep],
        cad_surface,
        cad_normals,
        T_init=T_coarse,
        max_iter=40,
        tol=1e-7,
        trim_ratio=0.9,
    )

    metrics = {
        "wear_threshold_mm": wear_threshold_mm,
        "n_surface_total": int(len(cloud_scan)),
        "n_surface_kept": n_keep,
        "frac_kept": float(n_keep / max(1, len(cloud_scan))),
        "point_to_plane_rmse_mm": float(p2p_rmse),
        "coarse_score": float(best_score),
    }
    return T_fine, metrics


def run_one_trial(
    original,
    worn,
    cad_surface,
    cad_normals,
    cad_holes,
    seed: int,
    wear_threshold_mm: float = 1.2,
) -> dict:
    rng = np.random.default_rng(seed)
    # local random rigid using this seed
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.deg2rad(rng.uniform(-25, 25))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
    T_scan = np.eye(4)
    T_scan[:3, :3] = R
    T_scan[:3, 3] = rng.uniform(-15, 15, size=3)

    # sample with local RNG noise
    cloud_true, _ = __import__("trimesh").sample.sample_surface(worn, 7000)
    cloud_true = cloud_true + rng.normal(0.0, 0.05, size=cloud_true.shape)
    holes_true = []
    from pipeline import BOHRUNGEN, HOLE_Z0

    for b in BOHRUNGEN:
        zs = np.linspace(HOLE_Z0 + 1.0, 22.0, 40)
        x = np.full_like(zs, b["xy"][0]) + rng.normal(0.0, 0.04, size=len(zs))
        y = np.full_like(zs, b["xy"][1]) + rng.normal(0.0, 0.04, size=len(zs))
        z = zs + rng.normal(0.0, 0.04, size=len(zs))
        holes_true.append(np.c_[x, y, z])
    holes_true = np.vstack(holes_true)

    cloud_scan = apply_T(cloud_true, T_scan)
    holes_scan = apply_T(holes_true, T_scan)

    T_est, m = align_wear_masked(
        cloud_scan, holes_scan, cad_surface, cad_normals, cad_holes, wear_threshold_mm
    )
    cloud_al = apply_T(cloud_scan, T_est)
    holes_al = apply_T(holes_scan, T_est)
    surf_rmse, hole_rmse = evaluate_alignment(cloud_al, holes_al, cad_surface, cad_holes)
    t_err, r_err = transform_error_mm_deg(T_est, np.linalg.inv(T_scan))

    return {
        "seed": seed,
        "surface_rmse_mm": surf_rmse,
        "datum_rmse_mm": hole_rmse,
        "pose_translation_error_mm": t_err,
        "pose_rotation_error_deg": r_err,
        "frac_kept": m["frac_kept"],
        "n_kept": m["n_surface_kept"],
    }


def summarize(trials: list[dict]) -> dict:
    keys = [
        "surface_rmse_mm",
        "datum_rmse_mm",
        "pose_translation_error_mm",
        "pose_rotation_error_deg",
        "frac_kept",
    ]
    out = {"n_trials": len(trials)}
    for k in keys:
        vals = np.array([t[k] for t in trials], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "median": float(np.median(vals)),
        }
    # gate: how often datum < 0.5 mm
    datum = np.array([t["datum_rmse_mm"] for t in trials])
    rot = np.array([t["pose_rotation_error_deg"] for t in trials])
    out["gate_datum_lt_0_5mm_pct"] = float(100.0 * np.mean(datum < 0.5))
    out["gate_datum_lt_1_0mm_pct"] = float(100.0 * np.mean(datum < 1.0))
    out["gate_datum_lt_1_2mm_pct"] = float(100.0 * np.mean(datum < 1.2))
    # "success" = not flipped (~180°) and datum under 2 mm
    ok = (rot < 30.0) & (datum < 2.0)
    out["success_rate_pct"] = float(100.0 * np.mean(ok))
    if ok.any():
        out["success_only"] = {}
        for k in keys:
            vals = np.array([t[k] for t, o in zip(trials, ok) if o], dtype=np.float64)
            out["success_only"][k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "n": int(len(vals)),
            }
    return out


def main(n_seeds: int = 30, wear_threshold_mm: float = 1.2) -> None:
    print("=== Wear-mask + multi-seed benchmark ===")
    print("In plain words: ignore worn points, trust holes, repeat many times.\n")

    original, _, _ = make_original_tool()
    worn, _ = make_worn_stock()
    cad_holes = cad_hole_landmarks()
    cad_surface = sample_cloud(original, 10000)
    print("Estimating CAD normals (once)…")
    cad_normals = estimate_normals(cad_surface, k=20)

    trials = []
    for i in range(n_seeds):
        seed = 1000 + i * 17
        t = run_one_trial(
            original, worn, cad_surface, cad_normals, cad_holes, seed, wear_threshold_mm
        )
        trials.append(t)
        print(
            f"  seed {seed}: datum={t['datum_rmse_mm']:.3f} mm  "
            f"pose={t['pose_translation_error_mm']:.3f} mm / {t['pose_rotation_error_deg']:.2f}°  "
            f"kept={100*t['frac_kept']:.0f}%"
        )

    summary = summarize(trials)
    report = {
        "plain_spanish": {
            "que_hicimos": (
                "Quitamos del ajuste los puntos de la zona desgastada y alineamos "
                "usando agujeros + superficie sana. Repetimos muchas veces con "
                "desalineaciones distintas para ver si es estable."
            ),
            "por_que_es_dificil": (
                "El scan y el CAD no son la misma forma: el metal gastado ya no "
                "coincide con el dibujo. Si usas todos los puntos, el desgaste "
                "empuja el resultado. Además la nube es ruido y no un sólido limpio."
            ),
            "que_miden_los_numeros": (
                "datum_rmse = error en los agujeros (lo importante para montaje). "
                "pose_translation/rotation = cuánto nos desviamos del movimiento "
                "verdadero (solo en el ejemplo sintético lo conocemos)."
            ),
        },
        "wear_threshold_mm": wear_threshold_mm,
        "summary": summary,
        "trials": trials,
    }

    out_path = OUT / "benchmark_wear_mask.json"
    out_path.write_text(json.dumps(report, indent=2))

    print("\n--- RESUMEN (media ± std) ---")
    for k in ("datum_rmse_mm", "surface_rmse_mm", "pose_translation_error_mm", "pose_rotation_error_deg"):
        s = summary[k]
        print(f"  {k}: {s['mean']:.3f} ± {s['std']:.3f} mm/deg  "
              f"(min {s['min']:.3f}, max {s['max']:.3f})")
    print(f"  % trials with datum < 0.5 mm: {summary['gate_datum_lt_0_5mm_pct']:.1f}%")
    print(f"  % trials with datum < 1.0 mm: {summary['gate_datum_lt_1_0mm_pct']:.1f}%")
    print(f"  % trials with datum < 1.2 mm: {summary['gate_datum_lt_1_2mm_pct']:.1f}%")
    print(f"  success rate (no flip + datum<2mm): {summary['success_rate_pct']:.1f}%")
    if "success_only" in summary:
        print("\n--- SOLO CORRIDAS OK (sin volteo 180°) ---")
        for k, s in summary["success_only"].items():
            print(f"  {k}: {s['mean']:.3f} ± {s['std']:.3f}  (n={s['n']})")
    print(f"\nWrote → {out_path}")


if __name__ == "__main__":
    main(n_seeds=30, wear_threshold_mm=1.2)
