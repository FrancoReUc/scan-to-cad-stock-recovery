#!/usr/bin/env python3
"""
CPU fallback: simulate a multi-view depth scan of the worn STL.

Fast path: dense surface sampling + front-facing visibility per camera
(good enough synthetic "GOM-like" cloud without Isaac GPU).

  python3 simulate_scan_raycast.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "isaac_scan"
OUT.mkdir(parents=True, exist_ok=True)
STL = ROOT / "out" / "02_worn_stock.stl"


def orbit_cameras(n: int = 12, radius: float = 120.0, elev_deg: float = 35.0):
    elev = np.deg2rad(elev_deg)
    for az in np.linspace(0, 2 * np.pi, n, endpoint=False):
        origin = np.array(
            [
                radius * np.cos(elev) * np.cos(az),
                radius * np.cos(elev) * np.sin(az),
                radius * np.sin(elev) + 15.0,
            ]
        )
        yield origin


def main(views: int = 12, n_sample: int = 40000):
    print("=== CPU scan fallback (surface sample + multi-view visibility) ===")
    mesh = trimesh.load(STL, force="mesh")
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_sample)
    normals = mesh.face_normals[face_idx]

    clouds = []
    for i, cam in enumerate(orbit_cameras(views)):
        view = pts - cam
        dist = np.linalg.norm(view, axis=1, keepdims=True)
        view_dir = view / np.maximum(dist, 1e-9)
        # keep front-facing points (scanner sees them)
        facing = np.sum(normals * (-view_dir), axis=1) > 0.15
        # keep only nearer half-ish to reduce back-side bleed without full occlusion
        d = dist.ravel()
        near = d < np.percentile(d[facing], 70) if facing.any() else np.zeros(len(d), dtype=bool)
        keep = facing & near
        sel = pts[keep]
        print(f"view {i+1}/{views}: {len(sel)} points")
        if len(sel):
            clouds.append(sel)

    merged = np.vstack(clouds)
    # unique-ish downsample by voxel
    voxel = 0.6  # mm
    keys = np.floor(merged / voxel).astype(np.int64)
    _, uniq = np.unique(keys, axis=0, return_index=True)
    pts_out = merged[uniq]
    pts_out = pts_out + np.random.default_rng(0).normal(0.0, 0.05, size=pts_out.shape)

    ply = OUT / "worn_isaac_scan.ply"
    asc = OUT / "worn_isaac_scan.asc"
    with ply.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts_out)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in pts_out:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    with asc.open("w") as f:
        for p in pts_out:
            f.write(f"{p[0]:.6f};{p[1]:.6f};{p[2]:.6f}\n")

    report = {
        "mode": "cpu_multiview_surface_fallback",
        "plain_spanish": (
            "Isaac Sim en este momento no ve la GPU del contenedor, así que "
            "simulamos el escaneo en CPU: muchas 'cámaras' alrededor de la pieza "
            "gastada, quedándonos con los puntos visibles de cada vista. "
            "Sirve para seguir el pipeline mientras se arregla Isaac."
        ),
        "n_points": int(len(pts_out)),
        "bbox_mm": {"min": pts_out.min(0).tolist(), "max": pts_out.max(0).tolist()},
        "outputs": {"ply": str(ply), "asc": str(asc)},
        "isaac_script": str(ROOT / "isaac_scan_worn.py"),
    }
    (OUT / "isaac_scan_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {len(pts_out)} points → {ply}")


if __name__ == "__main__":
    main()
