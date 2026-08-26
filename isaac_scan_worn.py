#!/usr/bin/env python3
"""
Realistic 360° multi-pass depth scan of worn stock in Isaac Sim.

Features
--------
- ~250–300 camera views (configurable)
- Second pass with part FLIPPED → scans the bottom face (table contact side)
- Fixture spacer so low / underside grazing views see more edge
- Scan realism: Gaussian noise, random dropout, patch holes, flying outliers

Run INSIDE isaac-sim container:
  /isaac-sim/python.sh .../isaac_scan_worn.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
parser.add_argument("--target-views", type=int, default=280, help="Approx total captures (both passes)")
parser.add_argument("--views-azim", type=int, default=0, help="Override azimuth count (0=auto)")
parser.add_argument("--elevations", type=str, default="", help="Override elevation list (comma deg)")
parser.add_argument("--resolution", type=int, default=640)
parser.add_argument("--radius-scale", type=float, default=3.0)
parser.add_argument("--max-points", type=int, default=280_000)
parser.add_argument("--voxel-mm", type=float, default=0.20)
parser.add_argument("--flip-pass", action="store_true", default=True)
parser.add_argument("--no-flip-pass", action="store_false", dest="flip_pass")
parser.add_argument("--fixture-mm", type=float, default=4.0, help="Lift part off table [mm]")
parser.add_argument("--noise-mm", type=float, default=0.045, help="σ of point noise")
parser.add_argument("--dropout", type=float, default=0.06, help="Random point dropout fraction")
parser.add_argument("--depth-holes", type=int, default=18, help="Small holes per depth frame (avg)")
parser.add_argument("--cloud-patches", type=int, default=0, help="Fused-cloud micro patches (0=auto)")
parser.add_argument("--patch-radius-mm", type=str, default="0.35,1.2", help="Patch radius range mm")
parser.add_argument("--outlier-mm", type=float, default=0.25, help="Sparse flying outliers σ")
parser.add_argument("--outlier-frac", type=float, default=0.004)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--save-raw", action="store_true", default=True)
parser.add_argument("--no-save-raw", action="store_false", dest="save_raw")
parser.add_argument(
    "--stl",
    type=str,
    default="/home/highendpc/Franco/3dscanner/poc_stock_recovery/out/02_worn_stock.stl",
)
parser.add_argument(
    "--out-dir",
    type=str,
    default="/home/highendpc/Franco/3dscanner/poc_stock_recovery/out/isaac_scan",
)
args, _ = parser.parse_known_args()

simulation_app = SimulationApp({"headless": not args.gui})

import numpy as np
import omni.timeline
import trimesh
from isaacsim.core.experimental.objects import Cube, DomeLight
from isaacsim.core.experimental.utils.transform import euler_angles_to_quaternion
from isaacsim.sensors.camera import Camera
from pxr import Gf, UsdGeom, Vt


OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "isaac_scan_internal.log"
RAW_DIR = OUT / "raw_views"
VIEW_IDX = 0
RNG = np.random.default_rng(args.seed)


def log(msg: str) -> None:
    print(msg, flush=True)
    with LOG.open("a") as f:
        f.write(msg + "\n")


def load_worn_mesh_meters(stl_path: str, fixture_m: float = 0.0):
    mesh = trimesh.load(stl_path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Could not load mesh from {stl_path}")
    verts_mm = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    center_xy_mm = verts_mm[:, :2].mean(axis=0)
    zmin_mm = float(verts_mm[:, 2].min())
    verts_m = verts_mm * 0.001
    verts_m[:, 0] -= center_xy_mm[0] * 0.001
    verts_m[:, 1] -= center_xy_mm[1] * 0.001
    verts_m[:, 2] -= zmin_mm * 0.001
    verts_m[:, 2] += fixture_m  # spacer above invisible table

    extents_m = mesh.extents * 0.001
    centering_mm = {
        "center_xy_mm": center_xy_mm.tolist(),
        "zmin_mm": zmin_mm,
        "fixture_mm": float(fixture_m * 1000.0),
        "note": "scan_mm = stl_mm - [cx,cy,zmin] + fixture; CAD frame ← invert that",
    }
    return verts_m, faces, extents_m, centering_mm


def flip_mesh_180_x(verts: np.ndarray, fixture_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Flip part for bottom scan; return new verts + inv(T) to map cloud → upright frame."""
    c = verts.mean(axis=0)
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])

    def T_translate(t):
        T = np.eye(4)
        T[:3, 3] = t
        return T

    T_rot = np.eye(4)
    T_rot[:3, :3] = R
    T_to_flip = T_translate(c) @ T_rot @ T_translate(-c)

    v_h = np.column_stack([verts, np.ones(len(verts))])
    v_tmp = (T_to_flip @ v_h.T).T[:, :3]
    dz = float(v_tmp[:, 2].min())
    T_ground = T_translate([0.0, 0.0, -dz])
    T_fixture = T_translate([0.0, 0.0, fixture_m])
    T_full = T_fixture @ T_ground @ T_to_flip

    v_flip = (T_full @ v_h.T).T[:, :3]
    T_inv = np.linalg.inv(T_full)
    return v_flip, T_inv


def create_usd_mesh(stage, prim_path: str, vertices: np.ndarray, faces: np.ndarray):
    if stage.GetPrimAtPath(prim_path):
        stage.RemovePrim(prim_path)
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in vertices]))
    flat = faces.reshape(-1).tolist()
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(flat))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(faces)))
    mesh.GetSubdivisionSchemeAttr().Set("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.40, 0.42, 0.44)]))
    mins, maxs = vertices.min(axis=0), vertices.max(axis=0)
    mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float, mins)), Gf.Vec3f(*map(float, maxs))])
    return mesh


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def look_at_usd_quat(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 0.0, 1.0])):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    up = np.asarray(up, dtype=np.float64)
    if abs(np.dot(forward, up)) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8:
        up = np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, up)
    right = right / (np.linalg.norm(right) + 1e-12)
    cam_up = np.cross(right, forward)
    cam_up = cam_up / (np.linalg.norm(cam_up) + 1e-12)
    R = np.column_stack([right, cam_up, -forward])
    return rotmat_to_quat_wxyz(R)


def apply_T_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    h = np.c_[pts, np.ones(len(pts))]
    return (h @ T.T)[:, :3]


def build_view_schedule(target: int, flip_pass: bool) -> tuple[list[float], int, list[float], int]:
    """Return elevations, n_azim upright, underside elevs, n_azim flip pass."""
    if args.elevations.strip():
        elevs = [float(x) for x in args.elevations.split(",") if x.strip()]
        az = args.views_azim if args.views_azim > 0 else max(8, target // max(1, len(elevs)))
        underside = [-12.0, -25.0] if not flip_pass else []
        return elevs, az, underside, az

    # Auto grid targeting ~target views total (both passes)
    n_passes = 2 if flip_pass else 1
    per_pass = max(130, (target + n_passes - 1) // n_passes)
    elevs = [8.0, 18.0, 28.0, 38.0, 52.0, 65.0, 78.0, 88.0]
    underside = [-8.0, -18.0, -30.0]
    n_rings_upright = len(elevs) + len(underside)
    n_rings_flip = len(elevs)
    az_up = args.views_azim if args.views_azim > 0 else max(14, (per_pass - 1) // n_rings_upright)
    az_flip = max(12, (per_pass - 1) // n_rings_flip)
    return elevs, az_up, underside, az_flip


def _patch_radius_mm() -> tuple[float, float]:
    a, b = (float(x) for x in args.patch_radius_mm.split(",")[:2])
    return min(a, b), max(a, b)


def punch_depth_holes(valid: np.ndarray, h: int, w: int) -> np.ndarray:
    """Many small holes in depth — speckled dropout, not cartoon craters."""
    n_holes = max(6, int(RNG.poisson(max(4.0, args.depth_holes))))
    for _ in range(n_holes):
        # tiny patches in image space (~3–12 px side)
        side = int(RNG.integers(max(3, h // 80), max(5, h // 35)))
        ch = side + int(RNG.integers(0, max(1, side // 2)))
        cw = side + int(RNG.integers(0, max(1, side // 2)))
        cy = int(RNG.integers(0, max(1, h - ch)))
        cx = int(RNG.integers(0, max(1, w - cw)))
        valid[cy : cy + ch, cx : cx + cw] = False
    return valid


def apply_cloud_micro_patches(pts: np.ndarray) -> np.ndarray:
    """Many small 3D patches removed — fine peppered gaps."""
    if len(pts) < 500:
        return pts
    r_min, r_max = _patch_radius_mm()
    n_auto = max(80, int(len(pts) * 0.0008))
    n_patches = args.cloud_patches if args.cloud_patches > 0 else n_auto
    keep = np.ones(len(pts), dtype=bool)
    for _ in range(n_patches):
        idx = int(RNG.integers(0, len(pts)))
        center = pts[idx]
        r = float(RNG.uniform(r_min, r_max))
        keep &= np.linalg.norm(pts - center, axis=1) > r
    return pts[keep]


def voxel_downsample(pts: np.ndarray, voxel_mm: float) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_mm).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def apply_scan_realism(pts_mm: np.ndarray) -> tuple[np.ndarray, dict]:
    """GOM-like imperfections on fused cloud (mm)."""
    n0 = len(pts_mm)
    if n0 == 0:
        return pts_mm, {"n_in": 0, "n_out": 0}

    pts = pts_mm.copy()

    # Structured-light / triangulation noise (heteroscedastic: more on tall Z)
    z_span = max(1.0, float(pts[:, 2].max() - pts[:, 2].min()))
    local_sigma = args.noise_mm * (0.6 + 0.8 * (pts[:, 2] / z_span))
    pts += RNG.normal(0.0, 1.0, pts.shape) * local_sigma[:, None]

    # Random dropout (occlusion / no return)
    if args.dropout > 0:
        keep = RNG.random(len(pts)) > args.dropout
        pts = pts[keep]

    # Patch dropout — many tiny clusters (speckle, not Swiss cheese)
    if len(pts) > 500:
        pts = apply_cloud_micro_patches(pts)

    # Flying outliers
    n_out = int(len(pts) * args.outlier_frac)
    if n_out > 0:
        outliers = pts[RNG.choice(len(pts), n_out, replace=True)]
        outliers += RNG.normal(0.0, args.outlier_mm, outliers.shape)
        pts = np.vstack([pts, outliers])

    stats = {
        "n_in": int(n0),
        "n_out": int(len(pts)),
        "noise_mm": args.noise_mm,
        "dropout": args.dropout,
        "depth_holes_per_frame": args.depth_holes,
        "patch_radius_mm": list(_patch_radius_mm()),
        "outlier_frac": args.outlier_frac,
    }
    return pts, stats


def capture_points(camera: Camera, settle: int = 16, max_per_view: int = 50_000) -> np.ndarray:
    last_stats = None
    for _ in range(settle):
        simulation_app.update()
        pc = camera.get_pointcloud(device="cpu", world_frame=True)
        if pc is not None:
            if hasattr(pc, "numpy"):
                pc = pc.numpy()
            pc = np.asarray(pc)
            if pc.ndim == 2 and pc.shape[0] > 40 and pc.shape[1] >= 3:
                ok = np.isfinite(pc).all(axis=1)
                pc = pc[ok][:, :3]
                if len(pc) > 40:
                    if len(pc) > max_per_view:
                        sel = RNG.choice(len(pc), max_per_view, replace=False)
                        pc = pc[sel]
                    return pc

        depth = camera.get_depth(device="cpu")
        if depth is None:
            continue
        if hasattr(depth, "numpy"):
            depth = depth.numpy()
        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim != 2 or depth.size == 0:
            continue
        finite = np.isfinite(depth)
        last_stats = {"finite": int(finite.sum()), "gt0": int((depth > 0).sum())}
        valid = finite & (depth > 1e-4) & (depth < 50.0)

        # Many small depth holes (fine speckle)
        if valid.sum() > 100:
            h, w = depth.shape
            valid = punch_depth_holes(valid, h, w)

        if valid.sum() < 40:
            continue
        ys, xs = np.where(valid)
        if len(xs) > max_per_view:
            sel = RNG.choice(len(xs), max_per_view, replace=False)
            xs, ys = xs[sel], ys[sel]
        pts2d = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        depths = depth[ys, xs]
        try:
            world = camera.get_world_points_from_image_coords(pts2d, depths, device="cpu")
            if hasattr(world, "numpy"):
                world = world.numpy()
            world = np.asarray(world)
            if world.ndim == 2 and world.shape[0] > 40:
                ok = np.isfinite(world).all(axis=1)
                world = world[ok][:, :3]
                if len(world) > 40:
                    return world
        except Exception as e:
            log(f"  depth→world failed: {e}")
            continue
    if last_stats is not None:
        log(f"  depth stats (empty): {last_stats}")
    return np.empty((0, 3))


def save_view_images(camera: Camera, pass_label: str, label: str) -> dict | None:
    """Save RGB + depth PNG for one camera capture."""
    global VIEW_IDX
    if not args.save_raw:
        return None
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for _ in range(6):
            simulation_app.update()
        rgba = camera.get_rgba(device="cpu")
        depth = camera.get_depth(device="cpu")
        stem = f"{VIEW_IDX:04d}_{pass_label}_{label}"
        info = {"idx": VIEW_IDX, "pass": pass_label, "label": label, "stem": stem}
        if rgba is not None:
            arr = np.asarray(rgba)
            if hasattr(arr, "numpy"):
                arr = arr.numpy()
            rgb_path = RAW_DIR / f"{stem}_rgb.png"
            plt.imsave(rgb_path, arr[:, :, :3])
            info["rgb"] = str(rgb_path)
        if depth is not None:
            d = np.asarray(depth)
            if hasattr(d, "numpy"):
                d = d.numpy()
            dep_path = RAW_DIR / f"{stem}_depth.png"
            plt.imsave(dep_path, np.nan_to_num(d, nan=0.0), cmap="turbo")
            info["depth"] = str(dep_path)
        VIEW_IDX += 1
        return info
    except Exception as e:
        log(f"  raw save failed {label}: {e}")
        VIEW_IDX += 1
        return None


def write_raw_gallery(raw_manifest: list[dict]) -> Path:
    """Simple HTML gallery of all saved camera frames."""
    html_path = RAW_DIR / "index.html"
    rows = []
    for item in raw_manifest:
        stem = item.get("stem", "")
        label = item.get("label", "")
        p = item.get("pass", "")
        rgb = f"{stem}_rgb.png" if item.get("rgb") else ""
        dep = f"{stem}_depth.png" if item.get("depth") else ""
        rows.append(
            f'<div class="card"><h3>{item.get("idx", "")} — {p} / {label}</h3>'
            f'<img src="{stem}_rgb.png" alt="rgb"/><img src="{stem}_depth.png" alt="depth"/></div>'
            if rgb and dep
            else ""
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Isaac raw scan views ({len(raw_manifest)})</title>
<style>
body{{font-family:sans-serif;background:#141820;color:#e8ecf0;margin:20px}}
.card{{display:inline-block;vertical-align:top;margin:8px;padding:8px;background:#1e2630;border-radius:8px;max-width:340px}}
.card img{{max-width:320px;display:block;margin:4px 0}}
h1{{font-size:1.2rem}} .path{{color:#6cf;font-size:0.85rem}}
</style></head><body>
<h1>Raw camera captures — Isaac Sim scan</h1>
<p class="path">{html_path.parent}</p>
<p>{len(raw_manifest)} views (RGB + depth per view). Pasada <b>upright</b> + <b>flipped_bottom</b>.</p>
{"".join(rows)}
</body></html>"""
    html_path.write_text(html)
    return html_path


def save_cloud(path_ply: Path, path_asc: Path, pts_mm: np.ndarray):
    with path_ply.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts_mm)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in pts_mm:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    with path_asc.open("w") as f:
        for p in pts_mm:
            f.write(f"{p[0]:.6f};{p[1]:.6f};{p[2]:.6f}\n")


def run_pass(
    camera: Camera,
    stage,
    verts,
    faces,
    extents_m,
    elevs,
    n_azim,
    underside_elevs,
    pass_label: str,
    T_cloud_to_original: np.ndarray | None = None,
    raw_manifest: list | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    create_usd_mesh(stage, "/World/WornTool", verts, faces)
    for _ in range(20):
        simulation_app.update()

    look_at = np.array([0.0, 0.0, float(extents_m[2] * 0.45 + verts[:, 2].mean())])
    radius = float(max(extents_m) * args.radius_scale + 0.10)
    radius = max(radius, float(max(extents_m) * 2.2 + 0.12))

    clouds: list[np.ndarray] = []
    meta: list[dict] = []

    def shoot(label: str, pos: np.ndarray, quat: np.ndarray, usd_axes: bool):
        try:
            camera.set_world_pose(
                position=pos.tolist(),
                orientation=quat.tolist(),
                camera_axes="usd" if usd_axes else "world",
            )
        except TypeError:
            camera.set_world_pose(position=pos.tolist(), orientation=quat.tolist())
        if raw_manifest is not None:
            ri = save_view_images(camera, pass_label, label)
            if ri:
                raw_manifest.append(ri)
        pts = capture_points(camera, settle=14, max_per_view=50_000)
        n = int(len(pts))
        if n > 0 and T_cloud_to_original is not None:
            pts = apply_T_points(pts, T_cloud_to_original)
        log(f"[{pass_label}] {label} → {n} pts")
        meta.append({"pass": pass_label, "label": label, "n_points": n, "cam_pos_m": pos.tolist()})
        if n > 0:
            clouds.append(pts)
        return n

    # Top-down
    cam_pos0 = np.array([0.0, 0.0, max(0.50, radius * 1.1)])
    cam_quat0 = euler_angles_to_quaternion(np.array([0.0, 90.0, 0.0]), degrees=True, extrinsic=False).numpy()
    shoot("top-down", cam_pos0, cam_quat0, usd_axes=False)

    azims = np.linspace(0.0, 360.0, n_azim, endpoint=False)
    for elev in elevs:
        elev_r = np.deg2rad(elev)
        for az in azims:
            az_r = np.deg2rad(float(az))
            if elev >= 0:
                pos = np.array(
                    [
                        radius * np.cos(elev_r) * np.cos(az_r),
                        radius * np.cos(elev_r) * np.sin(az_r),
                        radius * np.sin(elev_r) + look_at[2] * 0.12,
                    ]
                )
                pos[2] = max(pos[2], 0.03)
            else:
                # Camera below part looking up (underside / table side)
                elev_u = np.deg2rad(abs(elev))
                pos = np.array(
                    [
                        radius * 0.85 * np.cos(az_r),
                        radius * 0.85 * np.sin(az_r),
                        -radius * np.sin(elev_u) * 0.35,
                    ]
                )
            quat = look_at_usd_quat(pos, look_at)
            shoot(f"e{elev:.0f}_a{az:.0f}", pos, quat, usd_axes=True)

    return clouds, meta


def filter_part_points(merged_m: np.ndarray, extents_m: np.ndarray, fixture_m: float) -> np.ndarray:
    xy_lim = float(max(extents_m[:2]) * 0.78 + 0.018)
    z_lo = fixture_m * 0.2
    z_max = float(extents_m[2] + fixture_m + 0.008)  # tight — part height only
    keep = (
        (np.abs(merged_m[:, 0]) < xy_lim)
        & (np.abs(merged_m[:, 1]) < xy_lim)
        & (merged_m[:, 2] > z_lo)
        & (merged_m[:, 2] < z_max)
    )
    return merged_m[keep]


def main():
    if LOG.exists():
        LOG.unlink()

    fixture_m = args.fixture_mm * 0.001
    elevs, n_azim, underside, n_azim_flip = build_view_schedule(args.target_views, args.flip_pass)
    all_elevs = elevs + underside
    est_views = (1 + len(all_elevs) * n_azim) + (1 + len(elevs) * n_azim_flip if args.flip_pass else 0)

    log("=== Isaac Sim realistic 360° scan ===")
    log(f"STL: {args.stl}")
    log(f"target≈{args.target_views} views  upright={len(all_elevs)}×{n_azim}  flip={len(elevs)}×{n_azim_flip} (~{est_views} cap)")
    log(f"flip_pass={args.flip_pass}  noise={args.noise_mm}mm  dropout={args.dropout}")

    verts, faces, extents_m, centering_mm = load_worn_mesh_meters(args.stl, fixture_m)
    log(f"extents (m): {extents_m}  fixture={args.fixture_mm}mm")

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    # Matte dome, NO ground plane → bottom not blocked by floor mesh
    DomeLight("/World/DomeLight").set_intensities(550)
    # Small fixture block (scan table spacer) — visible in sim but doesn't hide bottom face
    fix_h = fixture_m
    Cube("/World/Fixture", sizes=[extents_m[0] * 0.35, extents_m[1] * 0.35, fix_h], positions=np.array([[0.0, 0.0, fix_h * 0.5]]))

    cam_pos0 = np.array([0.0, 0.0, 0.55])
    cam_quat0 = euler_angles_to_quaternion(np.array([0.0, 90.0, 0.0]), degrees=True, extrinsic=False).numpy()
    camera = Camera(
        prim_path="/World/ScanCam",
        position=cam_pos0,
        orientation=cam_quat0,
        frequency=20,
        resolution=(args.resolution, args.resolution),
        annotator_device="cpu",
    )
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    timeline.commit()
    camera.initialize()
    camera.set_lens_distortion_model("pinhole")
    try:
        usd_cam = UsdGeom.Camera.Get(stage, "/World/ScanCam")
        if usd_cam:
            usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.005, 100.0))
            usd_cam.GetFocalLengthAttr().Set(16.0)
    except Exception as e:
        log(f"camera tweak: {e}")
    camera.add_distance_to_image_plane_to_frame()
    camera.add_pointcloud_to_frame(include_unlabelled=True)
    for _ in range(40):
        simulation_app.update()

    all_clouds: list[np.ndarray] = []
    all_meta: list[dict] = []
    raw_manifest: list[dict] = []
    if args.save_raw:
        import shutil

        if RAW_DIR.exists():
            shutil.rmtree(RAW_DIR)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        log(f"Saving raw RGB/depth per view → {RAW_DIR}")

    # Pass 1 — upright (top + sides + low grazing + underside-from-below)
    c1, m1 = run_pass(
        camera, stage, verts, faces, extents_m, all_elevs, n_azim, underside, "upright", None, raw_manifest
    )
    all_clouds.extend(c1)
    all_meta.extend(m1)

    # Pass 2 — flipped 180° (BOTTOM face now visible as "top")
    T_inv = None
    if args.flip_pass:
        verts_flip, T_inv = flip_mesh_180_x(verts, fixture_m)
        c2, m2 = run_pass(
            camera,
            stage,
            verts_flip,
            faces,
            extents_m,
            elevs,
            n_azim_flip,
            [],
            "flipped_bottom",
            T_inv,
            raw_manifest,
        )
        all_clouds.extend(c2)
        all_meta.extend(m2)

    if not all_clouds:
        raise RuntimeError("No points captured in any view.")

    merged_m = np.vstack(all_clouds)
    log(f"raw merged: {len(merged_m)} from {sum(1 for m in all_meta if m['n_points']>0)}/{len(all_meta)} views")

    merged_m = filter_part_points(merged_m, extents_m, fixture_m)
    log(f"after AABB filter: {len(merged_m)}")
    if len(merged_m) < 500:
        raise RuntimeError("Too few points after filtering.")

    merged_mm = merged_m * 1000.0
    before_vox = len(merged_mm)
    merged_mm = voxel_downsample(merged_mm, args.voxel_mm)
    log(f"voxel {args.voxel_mm}mm: {before_vox} → {len(merged_mm)}")

    merged_mm, realism = apply_scan_realism(merged_mm)

    # Clip absurd outliers (multi-mm flying points from dropout/noise)
    z_cap = float(extents_m[2] * 1000.0 + args.fixture_mm + 2.5)
    z_floor = float(args.fixture_mm - 1.0)
    ok = (merged_mm[:, 2] >= z_floor) & (merged_mm[:, 2] <= z_cap)
    merged_mm = merged_mm[ok]
    realism["n_after_bbox_clip"] = int(len(merged_mm))
    log(f"realism: {realism}")

    if len(merged_mm) > args.max_points:
        merged_mm = merged_mm[RNG.choice(len(merged_mm), args.max_points, replace=False)]

    ply = OUT / "worn_isaac_scan.ply"
    asc = OUT / "worn_isaac_scan.asc"
    save_cloud(ply, asc, merged_mm)

    z = merged_mm[:, 2]
    z_lo_cut = float(np.percentile(z, 5))
    z_hi_cut = float(np.percentile(z, 95))
    coverage = {
        "z_p05_mm": float(np.percentile(z, 5)),
        "z_p50_mm": float(np.percentile(z, 50)),
        "z_p95_mm": float(np.percentile(z, 95)),
        "bottom_band_pts_z_lt_6mm": int((z < 6.0).sum()),
        "top_band_pts_z_gt_30mm": int((z > 30.0).sum()),
        "xy_span_mm": (merged_mm[:, :2].max(0) - merged_mm[:, :2].min(0)).tolist(),
        "views_nonzero": int(sum(1 for m in all_meta if m["n_points"] > 0)),
        "views_total": len(all_meta),
        "passes": 2 if args.flip_pass else 1,
    }

    report = {
        "mode": "isaac_sim_realistic_360_flip",
        "plain_spanish": (
            "Escaneo más realista: ~280 vistas, segunda pasada con la pieza "
            "volteada para capturar la cara de apoyo (la que no se veía), "
            "ruido, huecos y outliers como un GOM real."
        ),
        "stl_source": args.stl,
        "target_views": args.target_views,
        "views_total": len(all_meta),
        "elevations_deg": all_elevs,
        "views_azim": n_azim,
        "flip_pass": args.flip_pass,
        "fixture_mm": args.fixture_mm,
        "realism": realism,
        "resolution": args.resolution,
        "n_points_mm": int(len(merged_mm)),
        "voxel_mm": args.voxel_mm,
        "bbox_mm": {"min": merged_mm.min(axis=0).tolist(), "max": merged_mm.max(axis=0).tolist()},
        "coverage": coverage,
        "centering_mm": centering_mm,
        "per_view_summary": {
            "upright": sum(1 for m in all_meta if m["pass"] == "upright" and m["n_points"] > 0),
            "flipped_bottom": sum(1 for m in all_meta if m["pass"] == "flipped_bottom" and m["n_points"] > 0),
        },
        "outputs": {"ply": str(ply), "asc": str(asc)},
        "gom_reference_pts": 267880,
        "density_vs_gom_pct": round(100.0 * len(merged_mm) / 267880.0, 1),
    }
    (OUT / "isaac_scan_report.json").write_text(json.dumps(report, indent=2))
    (OUT / "centering_mm.json").write_text(json.dumps(centering_mm, indent=2))
    if args.save_raw and raw_manifest:
        gallery = write_raw_gallery(raw_manifest)
        (RAW_DIR / "manifest.json").write_text(json.dumps(raw_manifest, indent=2))
        report["raw_views"] = {
            "dir": str(RAW_DIR),
            "n_frames": len(raw_manifest),
            "gallery_html": str(gallery),
        }
        log(f"Raw images: {len(raw_manifest)} views → {RAW_DIR}")
        log(f"Gallery → {gallery}")
    log(f"Saved {len(merged_mm)} pts (~{report['density_vs_gom_pct']}% GOM) bottom_pts={coverage['bottom_band_pts_z_lt_6mm']}")
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"ERROR: {e}")
        try:
            simulation_app.close()
        except Exception:
            pass
        raise
