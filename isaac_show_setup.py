#!/usr/bin/env python3
"""
Isaac Sim GUI — scan cell setup (visual demo).

Shows: scan table, fixture, worn part, camera orbit rings, live ScanCam feed.
Raw scan images (full run) → out/isaac_scan/raw_views/

Run:
  docker exec -it isaac-sim bash -lc \
    '/isaac-sim/python.sh .../isaac_show_setup.py --gui'
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true", default=True)
parser.add_argument(
    "--stl",
    default="/home/highendpc/Franco/3dscanner/poc_stock_recovery/out/02_worn_stock.stl",
)
parser.add_argument(
    "--out-dir",
    default="/home/highendpc/Franco/3dscanner/poc_stock_recovery/out/isaac_scan",
)
args, _ = parser.parse_known_args()

simulation_app = SimulationApp({"headless": False})

import numpy as np
import omni.timeline
import omni.usd
import trimesh
from isaacsim.core.experimental.objects import Cube, Cylinder, DomeLight, Sphere
from isaacsim.core.experimental.utils.transform import euler_angles_to_quaternion
from isaacsim.sensors.camera import Camera
from pxr import Gf, UsdGeom, UsdLux, Vt

OUT = Path(args.out_dir)
RAW_DEMO = OUT / "raw_views" / "demo_gui"
RAW_DEMO.mkdir(parents=True, exist_ok=True)


def load_mesh_m(stl_path: str, fixture_m: float = 0.004):
    mesh = trimesh.load(stl_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64) * 0.001
    faces = np.asarray(mesh.faces, dtype=np.int64)
    c = verts.mean(axis=0)
    verts[:, 0] -= c[0]
    verts[:, 1] -= c[1]
    verts[:, 2] -= verts[:, 2].min()
    verts[:, 2] += fixture_m
    return verts, faces, mesh.extents * 0.001


def set_prim_color(stage, path: str, rgb: tuple[float, float, float]):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return
    g = UsdGeom.Gprim(prim)
    if g:
        g.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


def create_mesh(stage, path, verts, faces, color=(0.45, 0.47, 0.50)):
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in verts]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(faces.reshape(-1).tolist()))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(faces)))
    mesh.CreateDoubleSidedAttr(True)
    mesh.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    mins, maxs = verts.min(0), verts.max(0)
    mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float, mins)), Gf.Vec3f(*map(float, maxs))])


def look_at_usd_quat(eye, target, up=np.array([0.0, 0.0, 1.0])):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward) + 1e-12
    up = np.asarray(up, dtype=np.float64)
    if abs(np.dot(forward, up)) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right) + 1e-12
    cam_up = np.cross(right, forward)
    cam_up /= np.linalg.norm(cam_up) + 1e-12
    R = np.column_stack([right, cam_up, -forward])
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    q = np.array([w, x, y, z])
    return q / (np.linalg.norm(q) + 1e-12)


def build_scan_cell(stage, verts, faces, extents):
    """Workshop-ish scan cell: table, fixture, clutter, lights."""
    fixture_m = 0.004
    ex, ey, ez = extents

    # Scan table (dark steel plate)
    Cube("/World/ScanCell/Table", sizes=[1.2, 0.8, 0.025], positions=np.array([[0.0, 0.0, -0.0125]]))
    set_prim_color(stage, "/World/ScanCell/Table", (0.18, 0.19, 0.21))

    # Fixture blocks (aluminum pads — part sits 4 mm up)
    fix_idx = 0
    for dx, dy in [(-0.12, -0.06), (-0.12, 0.06), (0.12, -0.06), (0.12, 0.06)]:
        path = f"/World/ScanCell/Fixture_{fix_idx}"
        Cube(path, sizes=[0.04, 0.04, fixture_m], positions=np.array([[dx, dy, fixture_m * 0.5]]))
        set_prim_color(stage, path, (0.62, 0.64, 0.66))
        fix_idx += 1

    # Worn tool
    create_mesh(stage, "/World/ScanCell/WornTool", verts, faces, color=(0.42, 0.44, 0.46))

    # Background props (GOM-like cabinet + light tripod)
    Cube("/World/ScanCell/Cabinet", sizes=[0.35, 0.25, 0.9], positions=np.array([[0.55, -0.45, 0.45]]))
    set_prim_color(stage, "/World/ScanCell/Cabinet", (0.25, 0.28, 0.32))
    Cylinder("/World/ScanCell/LightStand", radii=0.015, heights=1.1, positions=np.array([[-0.55, 0.45, 0.55]]))
    set_prim_color(stage, "/World/ScanCell/LightStand", (0.12, 0.12, 0.12))
    Sphere("/World/ScanCell/LightHead", radii=0.04, positions=np.array([[-0.55, 0.45, 1.08]]))
    set_prim_color(stage, "/World/ScanCell/LightHead", (0.9, 0.85, 0.6))

    # Clamps (small red blocks)
    for i, (x, y) in enumerate([(-0.18, 0), (0.18, 0)]):
        Cube(f"/World/ScanCell/Clamp_{i}", sizes=[0.02, 0.06, 0.015], positions=np.array([[x, y, fixture_m + 0.008]]))
        set_prim_color(stage, f"/World/ScanCell/Clamp_{i}", (0.75, 0.2, 0.15))

    return fixture_m


def place_camera_markers(stage, extents, fixture_m):
    """Visible orbit rings — orange=side, yellow=underside, cyan=flip pass."""
    radius = float(max(extents) * 3.0 + 0.12)
    look_z = float(extents[2] * 0.45 + fixture_m)
    elev_rings = [15.0, 35.0, 55.0, 75.0]
    n_az = 12
    idx = 0
    for elev in elev_rings:
        er = np.deg2rad(elev)
        for az in np.linspace(0, 360, n_az, endpoint=False):
            ar = np.deg2rad(float(az))
            p = np.array(
                [
                    radius * np.cos(er) * np.cos(ar),
                    radius * np.cos(er) * np.sin(ar),
                    radius * np.sin(er) + look_z * 0.15,
                ]
            )
            p[2] = max(p[2], 0.03)
            Cube(f"/World/CamMarkers/Upright_{idx}", sizes=0.028, positions=p.reshape(1, 3))
            set_prim_color(stage, f"/World/CamMarkers/Upright_{idx}", (0.95, 0.45, 0.08))
            idx += 1

    # Underside ring (cameras below, looking up)
    for j, az in enumerate(np.linspace(0, 360, 8, endpoint=False)):
        ar = np.deg2rad(float(az))
        p = np.array([radius * 0.7 * np.cos(ar), radius * 0.7 * np.sin(ar), -0.06])
        Cube(f"/World/CamMarkers/Under_{j}", sizes=0.025, positions=p.reshape(1, 3))
        set_prim_color(stage, f"/World/CamMarkers/Under_{j}", (0.95, 0.85, 0.1))

    # Flip-pass ring (lighter cyan — second scan after rotating part)
    for k, az in enumerate(np.linspace(0, 360, 10, endpoint=False)):
        ar = np.deg2rad(float(az))
        er = np.deg2rad(40.0)
        p = np.array(
            [
                radius * 0.95 * np.cos(er) * np.cos(ar),
                radius * 0.95 * np.sin(er) * np.sin(ar),
                radius * np.sin(er) + look_z * 0.1,
            ]
        )
        Cube(f"/World/CamMarkers/Flip_{k}", sizes=0.022, positions=p.reshape(1, 3))
        set_prim_color(stage, f"/World/CamMarkers/Flip_{k}", (0.15, 0.75, 0.85))


def save_frame(camera, tag: str):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rgba = camera.get_rgba(device="cpu")
        depth = camera.get_depth(device="cpu")
        if rgba is not None:
            arr = np.asarray(rgba)
            if hasattr(arr, "numpy"):
                arr = arr.numpy()
            plt.imsave(RAW_DEMO / f"{tag}_rgb.png", arr[:, :, :3])
        if depth is not None:
            d = np.asarray(depth)
            if hasattr(d, "numpy"):
                d = d.numpy()
            plt.imsave(RAW_DEMO / f"{tag}_depth.png", np.nan_to_num(d, nan=0.0), cmap="turbo")
    except Exception as e:
        print(f"  (demo save failed: {e})", flush=True)


def main():
    print("=== Isaac Sim SCAN CELL (GUI) ===", flush=True)
    print("Pieza: 02_worn_stock.stl (sintética del pipeline)", flush=True)
    print("Naranja = cámaras pasada 1 (360°) | Amarillo = desde abajo | Cyan = pasada volteada", flush=True)
    print(f"Raw images (scan completo): {OUT / 'raw_views'}/", flush=True)
    print(f"Demo frames (esta GUI):       {RAW_DEMO}/", flush=True)
    print("Viewport: selecciona ScanCam para ver lo que captura la cámara.\n", flush=True)

    fixture_m = 0.004
    verts, faces, extents = load_mesh_m(args.stl, fixture_m)
    stage = omni.usd.get_context().get_stage()

    build_scan_cell(stage, verts, faces, extents)
    place_camera_markers(stage, extents, fixture_m)

    # Lighting — less flat than default dome-only
    DomeLight("/World/DomeLight").set_intensities(450)
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(2800.0)
    key.CreateAngleAttr(1.2)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, 0.0))

    radius = float(max(extents) * 3.0 + 0.12)
    look_z = float(extents[2] * 0.45 + fixture_m)

    cam_pos = np.array([0.0, 0.0, max(0.55, radius * 1.05)])
    cam_quat = euler_angles_to_quaternion(np.array([0.0, 90.0, 0.0]), degrees=True, extrinsic=False).numpy()
    camera = Camera(
        prim_path="/World/ScanCam",
        position=cam_pos,
        orientation=cam_quat,
        frequency=20,
        resolution=(640, 640),
        annotator_device="cpu",
    )

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    timeline.commit()
    camera.initialize()
    camera.set_lens_distortion_model("pinhole")
    usd_cam = UsdGeom.Camera.Get(stage, "/World/ScanCam")
    if usd_cam:
        usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.005, 100.0))
        usd_cam.GetFocalLengthAttr().Set(16.0)
    camera.add_distance_to_image_plane_to_frame()

    azims = np.linspace(0, 360, 12, endpoint=False)
    elevs = [20.0, 45.0, 70.0]
    poses = [("top", cam_pos, cam_quat, False)]
    for elev in elevs:
        er = np.deg2rad(elev)
        for az in azims[::3]:
            ar = np.deg2rad(float(az))
            pos = np.array(
                [
                    radius * np.cos(er) * np.cos(ar),
                    radius * np.cos(er) * np.sin(ar),
                    radius * np.sin(er) + look_z * 0.12,
                ]
            )
            pos[2] = max(pos[2], 0.04)
            quat = look_at_usd_quat(pos, np.array([0.0, 0.0, look_z]))
            poses.append((f"e{elev:.0f}_a{az:.0f}", pos, quat, True))

    idx = 0
    frame = 0
    print("GUI: ScanCam orbitando. Guardando demo RGB/depth en raw_views/demo_gui/", flush=True)
    while simulation_app.is_running():
        simulation_app.update()
        frame += 1
        if frame % 100 == 0:
            name, pos, quat, usd = poses[idx % len(poses)]
            try:
                camera.set_world_pose(
                    position=pos.tolist(),
                    orientation=quat.tolist(),
                    camera_axes="usd" if usd else "world",
                )
            except TypeError:
                camera.set_world_pose(position=pos.tolist(), orientation=quat.tolist())
            for _ in range(8):
                simulation_app.update()
            save_frame(camera, f"{idx:03d}_{name}")
            print(f"  cam view {idx+1}/{len(poses)}  {name}  → demo saved", flush=True)
            idx += 1

    simulation_app.close()


if __name__ == "__main__":
    main()
