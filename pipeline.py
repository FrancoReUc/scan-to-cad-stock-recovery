#!/usr/bin/env python3
"""
PoC: Stock recovery from worn tooling — CAD Bohrungen + scan wear.

Why align CAD ↔ 3D scan?
------------------------
- CAD (original): exact mounting holes (Bohrungen) that attach the tool to the machine.
  These datums / axes are precise and usually still meaningful even when the
  functional face is worn.
- Scan (worn piece): real remaining material envelope after wear.
  Tells you what metal you still have to mill from.

Both are needed to place a *new* Teil inside the scrap:
  new part ⊂ worn envelope   AND   new part ⟂ / clears CAD hole volumes
  (or optionally reuses the hole pattern as a fixture constraint).

Run
---
  python pipeline.py
  python3 build_cad_compare.py   # CAD original vs worn viewer
  See WEAR_SYNTHESIS.md for wear model details.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)

# Mounting holes (Bohrungen) — machine attachment pattern [mm]
# Through the base plate; CAD knows them exactly.
BOHRUNGEN = [
    {"id": "B1", "xy": (-28.0, -12.0), "radius": 4.0},
    {"id": "B2", "xy": (-28.0, 11.2), "radius": 4.0},
    {"id": "B3", "xy": (27.0, -12.4), "radius": 4.0},
    {"id": "B4", "xy": (28.5, 12.0), "radius": 4.0},
]
HOLE_Z0, HOLE_Z1 = 0.0, 28.0  # through original body height
HOLE_CLEARANCE = 1.5  # keep new part this far from hole walls [mm]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _hole_cylinder(xy: tuple[float, float], radius: float, z0: float, z1: float) -> trimesh.Trimesh:
    h = z1 - z0
    cyl = trimesh.creation.cylinder(radius=radius, height=h, sections=32)
    cyl.apply_translation([xy[0], xy[1], z0 + h / 2])
    return cyl


def _bohrung_cutters() -> list[trimesh.Trimesh]:
    """Full-radius cutters for through-holes in the plate."""
    return [_hole_cylinder(b["xy"], b["radius"], HOLE_Z0, HOLE_Z1) for b in BOHRUNGEN]


def _subtract_bohrungen(solid: trimesh.Trimesh) -> trimesh.Trimesh:
    """Cut mounting holes through the solid (real negative space, not overlay)."""
    cutters = _bohrung_cutters()
    if not cutters:
        return solid.copy()
    try:
        cut = cutters[0] if len(cutters) == 1 else trimesh.boolean.union(cutters, engine="manifold")
        result = trimesh.boolean.difference([solid, cut], engine="manifold")
        if len(result.vertices) > 0:
            result.merge_vertices()
            trimesh.repair.fix_normals(result)
            return result
    except Exception:
        pass
    result = solid.copy()
    for cutter in cutters:
        try:
            result = trimesh.boolean.difference([result, cutter], engine="manifold")
        except Exception:
            continue
    result.merge_vertices()
    trimesh.repair.fix_normals(result)
    return result


def make_original_tool() -> tuple[trimesh.Trimesh, float, list[trimesh.Trimesh]]:
    """
    CAD stand-in: base plate + shank welded, with **real through-holes** (Bohrungen).
    """
    body = trimesh.creation.box(extents=[80.0, 40.0, 28.0])
    body.apply_translation([0.0, 0.0, 14.0])
    shank = trimesh.creation.cylinder(radius=8.0, height=22.0, sections=48)
    shank.apply_translation([0.0, 0.0, 28.0 + 11.0])

    try:
        solid = trimesh.boolean.union([body, shank], engine="manifold")
    except Exception:
        solid = trimesh.util.concatenate([body, shank])
        solid.merge_vertices()

    solid = _subtract_bohrungen(solid)

    # Datum cylinders for export / plots (same axes as cut holes)
    hole_meshes = _bohrung_cutters()

    vol_solid = 80.0 * 40.0 * 28.0 + np.pi * 8.0**2 * 22.0
    vol_holes = sum(np.pi * b["radius"] ** 2 * 28.0 for b in BOHRUNGEN)
    return solid, float(vol_solid - vol_holes), hole_meshes


# Wear synthesis defaults (see WEAR_SYNTHESIS.md)
WEAR_SEED = 42
WEAR_KANTEN_RADIUS_MM = (0.2, 1.1)
WEAR_CHIP_RADIUS_MM = (0.15, 0.55)
WEAR_N_CHIPS = 14
WEAR_MAX_EDGE_ANGLE_DEG = 150.0

WEAR_PRESETS: dict[str, dict] = {
    "kanten": {
        "label": "Kanten + caras + esquina",
        "desc": "Cubo: Kanten, mordiscos en caras planas y chunk en una esquina",
        "kanten": True,
        "chips": True,
        "face_wear": True,
        "corner_stone": True,
        "kanten_scale": 1.0,
        "plate_kanten_boost": 1.45,
        "shank_kanten_scale": 0.65,
        "n_chips_plate": 8,
        "n_chips_shank": 3,
        "n_face_patches": 6,
        "face_wear_scale": 0.82,
        "corner_blobs": 10,
        "corner_scale": 0.78,
        "hole_wear": True,
        "hole_wear_scale": 0.95,
    },
    "light": {
        "label": "Suave (caras + Kanten)",
        "desc": "Kanten suaves + pocos mordiscos en caras y agujeros (parcial)",
        "kanten": True,
        "chips": False,
        "face_wear": True,
        "corner_stone": False,
        "kanten_scale": 0.55,
        "plate_kanten_boost": 1.6,
        "shank_kanten_scale": 0.4,
        "n_chips_plate": 0,
        "n_chips_shank": 0,
        "n_face_patches": 4,
        "face_wear_scale": 0.6,
        "hole_wear": True,
        "hole_wear_scale": 0.55,
    },
    "corner_stone": {
        "label": "Chunk esquina (piedra)",
        "desc": "Trozo grande en esquina + desgaste parcial en agujeros",
        "kanten": True,
        "chips": False,
        "face_wear": False,
        "corner_stone": True,
        "kanten_scale": 0.35,
        "plate_kanten_boost": 1.2,
        "shank_kanten_scale": 0.25,
        "n_chips_plate": 0,
        "n_chips_shank": 0,
        "corner_blobs": 12,
        "corner_scale": 0.92,
        "hole_wear": True,
        "hole_wear_scale": 0.65,
    },
    "mixed": {
        "label": "Mixto (todo)",
        "desc": "Cubo + shank + agujeros con desgaste irregular (no anillos)",
        "kanten": True,
        "chips": True,
        "face_wear": True,
        "corner_stone": True,
        "kanten_scale": 0.85,
        "plate_kanten_boost": 1.35,
        "shank_kanten_scale": 0.6,
        "n_chips_plate": 8,
        "n_chips_shank": 3,
        "n_face_patches": 5,
        "face_wear_scale": 0.7,
        "corner_blobs": 10,
        "corner_scale": 0.6,
        "hole_wear": True,
        "hole_wear_scale": 0.95,
    },
}
WEAR_MAX_FACE_DEPTH_MM = 1.5
WEAR_CORNER_FACE_EXCLUSION_MM = 14.0
WEAR_DEFAULT_PRESET = "kanten"


def _cell_noise(x: float, y: float, z: float, scale: float = 6.0) -> float:
    """Deterministic 0..1 noise per spatial cell — uneven wear patches."""
    ix, iy, iz = int(np.floor(x / scale)), int(np.floor(y / scale)), int(np.floor(z / scale))
    seed = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ 0xC0FFEE
    return float(np.random.default_rng(seed & 0xFFFFFFFF).uniform(0.0, 1.0))


BOHRUNG_AXIS_CLEAR_MM = 1.8  # keep bore center clear for bolt / datum fit


def _bohrung_axis_protected(p: np.ndarray, margin: float = 0.0) -> bool:
    """Protect hole axis only — rims and walls may wear asymmetrically."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    if z < HOLE_Z0 - margin - 0.5 or z > HOLE_Z1 + margin + 0.5:
        return False
    for b in BOHRUNGEN:
        hx, hy = b["xy"]
        d_xy = float(np.hypot(x - hx, y - hy))
        if d_xy < b["radius"] - BOHRUNG_AXIS_CLEAR_MM - margin:
            return True
    return False


def _edge_on_bohrung_rim(a: np.ndarray, b: np.ndarray) -> bool:
    """Circular rim / wall edges — skip generic Kanten (too uniform if all chamfered)."""
    for pt in (a, b, (a + b) * 0.5):
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        if z < HOLE_Z0 - 0.5 or z > HOLE_Z1 + 0.5:
            continue
        for bdef in BOHRUNGEN:
            hx, hy = bdef["xy"]
            d_xy = float(np.hypot(x - hx, y - hy))
            if abs(d_xy - bdef["radius"]) < 1.8 and (
                z <= HOLE_Z0 + 2.5 or z >= HOLE_Z1 - 2.5 or HOLE_Z0 + 1 < z < HOLE_Z1 - 1
            ):
                return True
    return False


def _wear_point_protected(p: np.ndarray, margin: float = 0.0) -> bool:
    """Zones that must stay nominal: junction, mounting base, hole axes."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    r = float(np.hypot(x, y))
    if z < 30.0 and r < 9.5 + margin:
        return True
    if z < 7.0:
        return True
    if _bohrung_axis_protected(p, margin):
        return True
    return False


def _on_plate_body(p: np.ndarray) -> bool:
    """Mounting plate / cubo (z ≤ 28), excluding junction disk and base."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    if z > 28.5 or z < 8.0:
        return False
    if z > 26.0 and np.hypot(x, y) < 9.0:
        return False
    return True


def _on_shank_body(p: np.ndarray) -> bool:
    """Cylindrical shank above the plate."""
    return float(p[2]) > 29.5


def _is_plate_face_point(p: np.ndarray, tol: float = 2.0) -> bool:
    """Points on outer faces of the 80×40×28 plate (not shank)."""
    if not _on_plate_body(p):
        return False
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return (
        abs(abs(x) - 40.0) < tol
        or abs(abs(y) - 20.0) < tol
        or abs(z - 28.0) < tol
    )


def _is_working_zone(p: np.ndarray) -> bool:
    """Legacy: any functional wear zone (plate or shank)."""
    return _on_plate_body(p) or _on_shank_body(p)


def _collect_sharp_edge_segments(mesh: trimesh.Trimesh) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Sharp convex edges (Kanten) as segment list with dihedral angle."""
    verts = mesh.vertices
    segments: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}
    for i, (e0, e1) in enumerate(mesh.face_adjacency_edges):
        ang = float(mesh.face_adjacency_angles[i])
        if ang < np.radians(5.0):
            continue
        if ang > np.radians(WEAR_MAX_EDGE_ANGLE_DEG):
            continue
        key = (min(int(e0), int(e1)), max(int(e0), int(e1)))
        if key in segments:
            continue
        a, b = verts[e0], verts[e1]
        mid = (a + b) * 0.5
        if _wear_point_protected(mid):
            continue
        if _edge_on_bohrung_rim(a, b):
            continue
        segments[key] = (a.copy(), b.copy(), ang)
    return list(segments.values())


def _capsule_along_segment(a: np.ndarray, b: np.ndarray, radius: float) -> trimesh.Trimesh | None:
    """Capsule cutter aligned to a sharp edge — approximates chamfer/fillet."""
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 0.05:
        return None
    radius = float(min(radius, length * 0.45))
    cyl_h = max(length - 2.0 * radius, 0.08)
    cap = trimesh.creation.capsule(radius=radius, height=cyl_h, count=[8, 12])
    direction = vec / length
    cap.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction))
    cap.apply_translation((a + b) * 0.5)
    return cap


def _is_plate_edge(a: np.ndarray, b: np.ndarray) -> bool:
    """True if edge belongs to the plate/cubo, not the shank."""
    mid = (a + b) * 0.5
    return _on_plate_body(mid) or (float(mid[2]) <= 28.8 and float(np.hypot(mid[0], mid[1])) >= 8.5)


def _build_kanten_cutters(
    mesh: trimesh.Trimesh,
    rng: np.random.Generator,
    scale: float = 1.0,
    plate_boost: float = 1.0,
    shank_scale: float = 1.0,
) -> list[trimesh.Trimesh]:
    """Chamfer capsules on sharp edges — boosted on plate Kanten, lighter on shank."""
    if scale <= 0:
        return []
    cutters: list[trimesh.Trimesh] = []
    lo, hi = WEAR_KANTEN_RADIUS_MM
    for a, b, ang in _collect_sharp_edge_segments(mesh):
        mid = (a + b) * 0.5
        # Patchy wear — skip varies by location (not every edge chamfered)
        if _cell_noise(mid[0], mid[1], mid[2], scale=7.0) > 0.78:
            continue
        sharpness = 1.0 - ang / np.pi
        radius = rng.uniform(lo, hi) * (0.45 + 0.55 * sharpness) * scale
        radius *= rng.uniform(0.55, 1.35)
        if _is_plate_edge(a, b):
            radius *= plate_boost
        elif _on_shank_body(mid):
            radius *= shank_scale
        cap = _capsule_along_segment(a, b, radius)
        if cap is not None:
            cutters.append(cap)
    return cutters


def _sample_zone_points(
    mesh: trimesh.Trimesh, n: int, accept_fn, rng: np.random.Generator
) -> list[np.ndarray]:
    """Surface samples filtered to a wear zone (plate or shank)."""
    if n <= 0:
        return []
    pts, _ = trimesh.sample.sample_surface(mesh, max(n * 24, 48))
    rng.shuffle(pts)
    out: list[np.ndarray] = []
    for p in pts:
        if len(out) >= n:
            break
        if _wear_point_protected(p) or not accept_fn(p):
            continue
        out.append(p)
    return out


PLATE_FACE_IDS = ("+X", "-X", "+Y", "-Y", "TOP")


def _near_corner(p: np.ndarray, corner: np.ndarray | None, margin: float) -> bool:
    if corner is None:
        return False
    return float(np.linalg.norm(p - corner)) < margin


def _sample_plate_face_point(
    face: str, rng: np.random.Generator, avoid_corner: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Point on an outer plate face + unit normal pointing into solid."""
    hx, hy, z_top = 40.0, 20.0, 28.0
    for _ in range(40):
        if face == "+X":
            p = np.array([hx, rng.uniform(-hy + 3.0, hy - 3.0), rng.uniform(9.0, z_top - 0.5)])
            n = np.array([-1.0, 0.0, 0.0])
        elif face == "-X":
            p = np.array([-hx, rng.uniform(-hy + 3.0, hy - 3.0), rng.uniform(9.0, z_top - 0.5)])
            n = np.array([1.0, 0.0, 0.0])
        elif face == "+Y":
            p = np.array([rng.uniform(-hx + 5.0, hx - 5.0), hy, rng.uniform(9.0, z_top - 0.5)])
            n = np.array([0.0, -1.0, 0.0])
        elif face == "-Y":
            p = np.array([rng.uniform(-hx + 5.0, hx - 5.0), -hy, rng.uniform(9.0, z_top - 0.5)])
            n = np.array([0.0, 1.0, 0.0])
        elif face == "TOP":
            ang = rng.uniform(0.0, 2.0 * np.pi)
            r = rng.uniform(10.0, 36.0)
            p = np.array([r * np.cos(ang), r * np.sin(ang), z_top])
            n = np.array([0.0, 0.0, -1.0])
        else:
            return None
        if _wear_point_protected(p):
            continue
        if _near_corner(p, avoid_corner, WEAR_CORNER_FACE_EXCLUSION_MM):
            continue
        return p, n
    return None


def _face_scallop_cutter(
    p: np.ndarray, n: np.ndarray, rng: np.random.Generator, scale: float = 1.0
) -> trimesh.Trimesh:
    """Ellipsoidal patch on a flat face — shallow scallop, not a deep crater."""
    depth = min(rng.uniform(0.5, 1.35) * scale, WEAR_MAX_FACE_DEPTH_MM)
    tang_a = rng.uniform(4.0, 11.0) * scale
    tang_b = rng.uniform(3.5, 8.5) * scale
    blob = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
    blob.apply_scale(
        [
            tang_a * rng.uniform(0.8, 1.15),
            tang_b * rng.uniform(0.75, 1.1),
            depth,
        ]
    )
    blob.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], n))
    blob.apply_translation(p + n * (depth * 0.36))
    return blob


def _build_plate_face_wear_cutters(
    mesh: trimesh.Trimesh,
    rng: np.random.Generator,
    n_patches: int,
    scale: float = 1.0,
    avoid_corner: np.ndarray | None = None,
) -> list[trimesh.Trimesh]:
    """Scalloped patches on lateral + top faces of the cubo/placa."""
    if n_patches <= 0 or scale <= 0:
        return []
    cutters: list[trimesh.Trimesh] = []
    per_face = max(1, n_patches // len(PLATE_FACE_IDS))
    remainder = n_patches - per_face * len(PLATE_FACE_IDS)
    for i, face in enumerate(PLATE_FACE_IDS):
        count = per_face + (1 if i < remainder else 0)
        for _ in range(count):
            sample = _sample_plate_face_point(face, rng, avoid_corner=avoid_corner)
            if sample is None:
                continue
            p, n = sample
            cutters.append(_face_scallop_cutter(p, n, rng, scale=scale))
    return cutters


def _build_plate_chip_cutters(
    mesh: trimesh.Trimesh, rng: np.random.Generator, n: int
) -> list[trimesh.Trimesh]:
    """Micro-chips on cubo/placa — caras laterales, top, aristas."""
    cutters: list[trimesh.Trimesh] = []
    if n <= 0:
        return cutters
    # Bias: half on outer faces, half anywhere on plate body
    n_face = max(n // 2, n - 4)
    n_body = n - n_face
    pools = (
        _sample_zone_points(mesh, n_face * 3, _is_plate_face_point, rng)
        + _sample_zone_points(mesh, n_body * 3, _on_plate_body, rng)
    )
    rng.shuffle(pools)
    for p in pools:
        if len(cutters) >= n:
            break
        lo, hi = WEAR_CHIP_RADIUS_MM
        rad = rng.uniform(lo, hi * 1.15) * _cell_noise(p[0], p[1], p[2], scale=4.0)
        chip = trimesh.creation.icosphere(radius=max(rad, 0.1), subdivisions=2)
        chip.apply_translation(p)
        cutters.append(chip)
    return cutters


def _build_shank_chip_cutters(
    mesh: trimesh.Trimesh, rng: np.random.Generator, n: int
) -> list[trimesh.Trimesh]:
    """Micro-chips only on shank — fewer than plate."""
    cutters: list[trimesh.Trimesh] = []
    for p in _sample_zone_points(mesh, n * 4, _on_shank_body, rng):
        if len(cutters) >= n:
            break
        lo, hi = WEAR_CHIP_RADIUS_MM
        rad = rng.uniform(lo * 0.8, hi * 0.9) * _cell_noise(p[0], p[1], p[2], scale=4.0)
        chip = trimesh.creation.icosphere(radius=max(rad, 0.08), subdivisions=2)
        chip.apply_translation(p)
        cutters.append(chip)
    return cutters


def _build_micro_chip_cutters(
    mesh: trimesh.Trimesh,
    rng: np.random.Generator,
    n_plate: int = 10,
    n_shank: int = 4,
) -> list[trimesh.Trimesh]:
    """Plate + shank chips with most wear on the cubo."""
    return _build_plate_chip_cutters(mesh, rng, n_plate) + _build_shank_chip_cutters(mesh, rng, n_shank)


def _outer_box_corners() -> list[np.ndarray]:
    """Outer corners of the mounting plate (candidates for stone chunk)."""
    hx, hy = 40.0, 20.0
    return [
        np.array([sx * hx, sy * hy, z], dtype=np.float64)
        for sx, sy in itertools.product([-1, 1], repeat=2)
        for z in (0.0, 28.0)
    ]


def _pick_stone_corner(rng: np.random.Generator) -> np.ndarray:
    """Pick a top outer vertex of the cubo (±40, ±20, 28) away from Bohrungen."""
    hx, hy, z_top = 40.0, 20.0, 28.0
    top_corners = [
        np.array([sx * hx, sy * hy, z_top], dtype=np.float64)
        for sx, sy in itertools.product([-1, 1], repeat=2)
    ]
    corners = [c for c in top_corners if not _wear_point_protected(c, margin=0.5)]
    pool = corners if corners else top_corners
    if not pool:
        return np.array([38.0, 18.0, 28.0])

    def _score(c: np.ndarray) -> float:
        d_holes = min(np.hypot(c[0] - b["xy"][0], c[1] - b["xy"][1]) for b in BOHRUNGEN)
        d_center = float(np.hypot(c[0], c[1]))
        return d_holes + 0.15 * d_center + (8.0 if c[2] >= 20.0 else 0.0)

    pool.sort(key=_score, reverse=True)
    pick = pool[min(int(rng.integers(0, min(3, len(pool)))), len(pool) - 1)]
    return pick.copy()


def _build_bohrung_wear_cutters(rng: np.random.Generator, scale: float = 1.0) -> list[trimesh.Trimesh]:
    """
    Patchy, asymmetric wear on hole rims / walls — partial arcs, not full rings.
    Each hole gets a different random damage pattern (per-hole seed).
    """
    cutters: list[trimesh.Trimesh] = []
    for hi, bdef in enumerate(BOHRUNGEN):
        hx, hy, br = float(bdef["xy"][0]), float(bdef["xy"][1]), float(bdef["radius"])
        hrng = np.random.default_rng(int(rng.integers(0, 2**31)) ^ (hi + 1) * 0x9E3779B9)

        arc = np.radians(hrng.uniform(55.0, 145.0))
        theta0 = hrng.uniform(0.0, 2.0 * np.pi)
        for _ in range(int(hrng.integers(3, 7))):
            t = theta0 + hrng.uniform(0.0, arc) * hrng.choice([-1.0, 1.0])
            rin = br - hrng.uniform(0.15, 1.1) * scale
            px = hx + rin * np.cos(t)
            py = hy + rin * np.sin(t)
            pz = HOLE_Z1 - hrng.uniform(0.05, 1.2) * scale
            if _bohrung_axis_protected(np.array([px, py, pz])):
                continue
            rad = hrng.uniform(0.35, 1.15) * scale
            chip = trimesh.creation.icosphere(radius=max(rad, 0.12), subdivisions=2)
            chip.apply_scale(
                [
                    hrng.uniform(0.7, 1.5),
                    hrng.uniform(0.6, 1.35),
                    hrng.uniform(0.35, 0.9) * scale,
                ]
            )
            chip.apply_translation([px, py, pz])
            cutters.append(chip)

        if hrng.random() > 0.35:
            arc_b = np.radians(hrng.uniform(40.0, 100.0))
            tb0 = hrng.uniform(0.0, 2.0 * np.pi)
            for _ in range(int(hrng.integers(1, 4))):
                t = tb0 + hrng.uniform(0.0, arc_b) * hrng.choice([-1.0, 1.0])
                rin = br - hrng.uniform(0.1, 0.7) * scale
                px = hx + rin * np.cos(t)
                py = hy + rin * np.sin(t)
                pz = HOLE_Z0 + hrng.uniform(0.05, 0.9) * scale
                if _bohrung_axis_protected(np.array([px, py, pz])):
                    continue
                rad = hrng.uniform(0.2, 0.75) * scale
                chip = trimesh.creation.icosphere(radius=max(rad, 0.1), subdivisions=1)
                chip.apply_translation([px, py, pz])
                cutters.append(chip)

        for _ in range(int(hrng.integers(0, 4))):
            t = hrng.uniform(0.0, 2.0 * np.pi)
            z = hrng.uniform(HOLE_Z0 + 4.0, HOLE_Z1 - 4.0)
            rin = br - hrng.uniform(0.05, 0.65) * scale
            px = hx + rin * np.cos(t)
            py = hy + rin * np.sin(t)
            if _bohrung_axis_protected(np.array([px, py, z])):
                continue
            rad = hrng.uniform(0.2, 0.7) * scale
            chip = trimesh.creation.icosphere(radius=max(rad, 0.1), subdivisions=1)
            chip.apply_scale([1.0, 1.0, hrng.uniform(0.5, 1.4)])
            chip.apply_translation([px, py, z])
            cutters.append(chip)

    return cutters


def _build_stone_corner_chunk_cutters(
    corner: np.ndarray,
    rng: np.random.Generator,
    n_blobs: int = 14,
    scale: float = 1.0,
) -> list[trimesh.Trimesh]:
    """
    Irregular cluster at a cubo corner — visible broken chunk (piedra).
    Blobs spread INWARD from the corner vertex into solid material.
    """
    cutters: list[trimesh.Trimesh] = []
    cx, cy, cz = float(corner[0]), float(corner[1]), float(corner[2])
    ix = -1.0 if cx >= 0 else 1.0
    iy = -1.0 if cy >= 0 else 1.0
    iz = -1.0 if cz >= 14.0 else 1.0

    reach = min(10.0 * scale, 6.0 + 3.5 * scale)
    for _ in range(n_blobs):
        ox = ix * rng.uniform(1.0, reach) + rng.normal(0, 1.0 * scale)
        oy = iy * rng.uniform(1.0, reach * 0.78) + rng.normal(0, 0.9 * scale)
        oz = iz * rng.uniform(0.6, reach * 0.48) + rng.normal(0, 0.8 * scale)
        center = corner + np.array([ox, oy, oz])
        center[0] = float(np.clip(center[0], -37.0, 37.0))
        center[1] = float(np.clip(center[1], -18.0, 18.0))
        center[2] = float(np.clip(center[2], 2.0, 27.5))
        if _wear_point_protected(center):
            continue

        r = (
            rng.uniform(1.8, 4.2)
            * scale
            * (0.75 + 0.4 * _cell_noise(center[0], center[1], center[2], 3.5))
        )
        blob = trimesh.creation.icosphere(radius=max(r, 0.9), subdivisions=2)
        blob.apply_scale(
            [
                rng.uniform(0.6, 1.1) * scale,
                rng.uniform(0.55, 1.0) * scale,
                rng.uniform(0.5, 0.9) * scale,
            ]
        )
        rot = trimesh.transformations.random_rotation_matrix(rng.random(3))
        blob.apply_transform(rot)
        blob.apply_translation(center)
        cutters.append(blob)

    for _ in range(int(rng.integers(2, 5))):
        spur = corner + np.array([
            ix * rng.uniform(2.0, reach * 0.85),
            iy * rng.uniform(2.0, reach * 0.65),
            iz * rng.uniform(1.0, reach * 0.45),
        ]) + rng.normal(0, 1.2 * scale, 3)
        spur[0] = float(np.clip(spur[0], -37.0, 37.0))
        spur[1] = float(np.clip(spur[1], -18.0, 18.0))
        spur[2] = float(np.clip(spur[2], 2.0, 27.5))
        if _wear_point_protected(spur):
            continue
        s = trimesh.creation.icosphere(radius=rng.uniform(0.5, 1.6) * scale, subdivisions=1)
        s.apply_translation(spur)
        cutters.append(s)

    return cutters


def _build_cutters_for_preset(
    mesh: trimesh.Trimesh, preset: str, rng: np.random.Generator
) -> tuple[list[trimesh.Trimesh], dict]:
    cfg = WEAR_PRESETS.get(preset, WEAR_PRESETS[WEAR_DEFAULT_PRESET])
    cutters: list[trimesh.Trimesh] = []
    meta: dict = {"preset": preset, "corner": None}
    corner: np.ndarray | None = None

    if cfg.get("corner_stone"):
        corner = _pick_stone_corner(rng)
        meta["corner"] = [float(x) for x in corner]

    if cfg.get("kanten"):
        cutters.extend(
            _build_kanten_cutters(
                mesh,
                rng,
                scale=float(cfg.get("kanten_scale", 1.0)),
                plate_boost=float(cfg.get("plate_kanten_boost", 1.0)),
                shank_scale=float(cfg.get("shank_kanten_scale", 1.0)),
            )
        )
    if cfg.get("face_wear"):
        n_face = int(cfg.get("n_face_patches", 8))
        cutters.extend(
            _build_plate_face_wear_cutters(
                mesh,
                rng,
                n_patches=n_face,
                scale=float(cfg.get("face_wear_scale", 1.0)),
                avoid_corner=corner,
            )
        )
        meta["n_face_patches"] = n_face
    if cfg.get("chips"):
        cutters.extend(
            _build_micro_chip_cutters(
                mesh,
                rng,
                n_plate=int(cfg.get("n_chips_plate", 10)),
                n_shank=int(cfg.get("n_chips_shank", 4)),
            )
        )
    if cfg.get("hole_wear", True):
        cutters.extend(
            _build_bohrung_wear_cutters(rng, scale=float(cfg.get("hole_wear_scale", 0.85)))
        )
        meta["hole_wear"] = True
    if corner is not None:
        cutters.extend(
            _build_stone_corner_chunk_cutters(
                corner,
                rng,
                n_blobs=int(cfg.get("corner_blobs", 14)),
                scale=float(cfg.get("corner_scale", 1.0)),
            )
        )

    return cutters, meta


def _boolean_wear(base: trimesh.Trimesh, cutters: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Union all cutters, subtract once (manifold3d)."""
    if not cutters:
        return base.copy()
    try:
        cut = cutters[0] if len(cutters) == 1 else trimesh.boolean.union(cutters, engine="manifold")
        worn = trimesh.boolean.difference([base, cut], engine="manifold")
        if worn.is_watertight and len(worn.vertices) > 0:
            return worn
    except Exception:
        pass
    worn = base.copy()
    for c in cutters:
        try:
            worn = trimesh.boolean.difference([worn, c], engine="manifold")
        except Exception:
            continue
    return worn


def _write_wear_stats(stats: dict) -> None:
    (OUT / "wear_synthesis.json").write_text(json.dumps(stats, indent=2))


def make_worn_stock(
    preset: str = WEAR_DEFAULT_PRESET,
    seed: int | None = None,
) -> tuple[trimesh.Trimesh, float]:
    """
    Worn tool stock — preset selects deterioration style (see WEAR_PRESETS).

    Presets: kanten, light, corner_stone, mixed
    See WEAR_SYNTHESIS.md.
    """
    if preset not in WEAR_PRESETS:
        preset = WEAR_DEFAULT_PRESET
    use_seed = WEAR_SEED if seed is None else seed

    original, _, _ = make_original_tool()
    vol_orig = float(abs(original.volume))
    rng = np.random.default_rng(use_seed)

    cfg = WEAR_PRESETS[preset]
    cutters, cutter_meta = _build_cutters_for_preset(original, preset, rng)
    n_plate_chips = int(cfg.get("n_chips_plate", 0)) if cfg.get("chips") else 0
    n_shank_chips = int(cfg.get("n_chips_shank", 0)) if cfg.get("chips") else 0
    n_face_patches = int(cutter_meta.get("n_face_patches", 0))

    worn = _boolean_wear(original, cutters)
    worn.merge_vertices()
    worn.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(worn)
    trimesh.repair.fill_holes(worn)

    vol_mesh = float(abs(worn.volume))
    vol = vol_mesh
    wear_pct = float(max(0.0, 100.0 * (1.0 - vol / vol_orig)))

    stats = {
        "technique": cfg["label"],
        "preset": preset,
        "preset_desc": cfg["desc"],
        "seed": use_seed,
        "n_cutters_total": len(cutters),
        "n_chips_plate": n_plate_chips,
        "n_chips_shank": n_shank_chips,
        "n_face_patches": n_face_patches,
        "corner_stone_at": cutter_meta.get("corner"),
        "kanten_radius_mm": list(WEAR_KANTEN_RADIUS_MM),
        "chip_radius_mm": list(WEAR_CHIP_RADIUS_MM),
        "original_vol_mm3": vol_orig,
        "worn_vol_mm3": vol,
        "wear_pct": wear_pct,
        "components": len(worn.split()),
        "watertight": bool(worn.is_watertight),
    }
    _write_wear_stats(stats)
    return worn, vol


def make_candidate_part() -> trimesh.Trimesh:
    """New Teil to mill from scrap (small L-bracket)."""
    a = trimesh.creation.box(extents=[22.0, 16.0, 7.0])
    a.apply_translation([0.0, 0.0, 3.5])
    b = trimesh.creation.box(extents=[7.0, 16.0, 14.0])
    b.apply_translation([-7.5, 0.0, 7.0 + 3.5])
    return trimesh.util.concatenate([a, b])


# ---------------------------------------------------------------------------
# Clouds / alignment
# ---------------------------------------------------------------------------

def sample_hole_wall_cloud(n: int = 2000) -> np.ndarray:
    """Points on Bohrung cylinder walls — same geometry as cut holes in the mesh."""
    per = max(n // len(BOHRUNGEN), 64)
    pts = []
    for cyl in _bohrung_cutters():
        p, _ = trimesh.sample.sample_surface(cyl, per)
        pts.append(p)
    return np.vstack(pts)


def sample_cloud(mesh: trimesh.Trimesh, n: int = 8000, hole_fraction: float = 0.18) -> np.ndarray:
    """
    Scan-like surface cloud: mesh exterior + through-hole walls.
    Mesh from make_original_tool / make_worn_stock already includes Bohrungen;
    extra hole_fraction boosts datum visibility in synthetic scans.
    """
    n_hole = int(n * hole_fraction)
    n_body = max(n - n_hole, n // 2)
    pts_body, _ = trimesh.sample.sample_surface(mesh, n_body)
    pts_hole = sample_hole_wall_cloud(n_hole)
    pts = np.vstack([pts_body, pts_hole])
    return (pts + RNG.normal(0.0, 0.05, size=pts.shape)).astype(np.float64)


def sample_hole_axis_points(n_per_hole: int = 48) -> np.ndarray:
    """
    Synthetic proxy for fitted cylinder-axis points from scan data.
    In real data this would come from circle/cylinder fitting on Bohrungen.
    """
    pts = []
    for b in BOHRUNGEN:
        zs = np.linspace(HOLE_Z0 + 1.0, 22.0, n_per_hole)
        x = np.full_like(zs, b["xy"][0]) + RNG.normal(0.0, 0.04, size=n_per_hole)
        y = np.full_like(zs, b["xy"][1]) + RNG.normal(0.0, 0.04, size=n_per_hole)
        z = zs + RNG.normal(0.0, 0.04, size=n_per_hole)
        pts.append(np.c_[x, y, z])
    return np.vstack(pts)


def cad_hole_landmarks() -> np.ndarray:
    """Exact CAD hole-axis points (datums) sampled along each Bohrung axis."""
    pts = []
    for b in BOHRUNGEN:
        zs = np.linspace(HOLE_Z0 + 1, HOLE_Z1 - 1, 8)
        for z in zs:
            pts.append([b["xy"][0], b["xy"][1], z])
    return np.asarray(pts, dtype=np.float64)


def cad_hole_centers() -> np.ndarray:
    zc = 0.5 * (HOLE_Z0 + HOLE_Z1)
    return np.asarray([[b["xy"][0], b["xy"][1], zc] for b in BOHRUNGEN], dtype=np.float64)


def random_rigid(max_t: float = 15.0, max_deg: float = 25.0) -> np.ndarray:
    axis = RNG.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.deg2rad(RNG.uniform(-max_deg, max_deg))
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = RNG.uniform(-max_t, max_t, size=3)
    return T


def apply_T(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    h = np.c_[pts, np.ones(len(pts))]
    return (h @ T.T)[:, :3]


def rigid_transform_weighted(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    w = np.maximum(w, 1e-12)
    w = w / w.sum()
    mu_s = np.sum(src * w[:, None], axis=0)
    mu_d = np.sum(dst * w[:, None], axis=0)
    X = src - mu_s
    Y = dst - mu_d
    S = X.T @ (Y * w[:, None])
    U, _, Vt = np.linalg.svd(S)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def icp_basic(source: np.ndarray, target: np.ndarray, max_iter: int = 50, tol: float = 1e-5):
    src = source.copy()
    T_total = np.eye(4)
    tree = cKDTree(target)
    prev = np.inf
    for _ in range(max_iter):
        dist, idx = tree.query(src, k=1)
        matched = target[idx]
        mu_s, mu_t = src.mean(0), matched.mean(0)
        S = (src - mu_s).T @ (matched - mu_t) / len(src)
        U, _, Vt = np.linalg.svd(S)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = mu_t - R @ mu_s
        step = np.eye(4)
        step[:3, :3] = R
        step[:3, 3] = t
        T_total = step @ T_total
        src = apply_T(source, T_total)
        rmse = float(np.sqrt(np.mean(dist**2)))
        if abs(prev - rmse) < tol:
            break
        prev = rmse
    return T_total, prev


def estimate_normals(points: np.ndarray, k: int = 20) -> np.ndarray:
    tree = cKDTree(points)
    normals = np.zeros_like(points)
    for i, p in enumerate(points):
        _, idx = tree.query(p, k=min(k, len(points)))
        nn = points[idx]
        c = nn.mean(axis=0)
        X = nn - c
        cov = (X.T @ X) / max(1, len(nn))
        w, v = np.linalg.eigh(cov)
        n = v[:, np.argmin(w)]
        normals[i] = n / (np.linalg.norm(n) + 1e-12)
    # Orient normals outward from cloud centroid for consistency.
    center = points.mean(axis=0)
    sign = np.sign(np.sum((points - center) * normals, axis=1))
    sign[sign == 0] = 1.0
    normals *= sign[:, None]
    return normals


def _delta_from_twist(w: np.ndarray, t: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(w))
    if ang < 1e-12:
        R = np.eye(3)
    else:
        a = w / ang
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def icp_point_to_plane(
    source: np.ndarray,
    target: np.ndarray,
    target_normals: np.ndarray,
    T_init: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    trim_ratio: float = 0.8,
) -> tuple[np.ndarray, float]:
    T_total = np.eye(4) if T_init is None else T_init.copy()
    tree = cKDTree(target)
    prev = np.inf

    for _ in range(max_iter):
        src = apply_T(source, T_total)
        _, idx = tree.query(src, k=1)
        q = target[idx]
        n = target_normals[idx]
        residual = np.sum(n * (q - src), axis=1)

        k_keep = max(300, int(trim_ratio * len(residual)))
        keep = np.argpartition(np.abs(residual), k_keep - 1)[:k_keep]
        src_k = src[keep]
        q_k = q[keep]
        n_k = n[keep]
        b = np.sum(n_k * (q_k - src_k), axis=1)
        A = np.hstack([np.cross(src_k, n_k), n_k])

        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        w, t = x[:3], x[3:]
        step = _delta_from_twist(w, t)
        T_total = step @ T_total

        rmse = float(np.sqrt(np.mean(b**2)))
        if abs(prev - rmse) < tol:
            break
        prev = rmse

    return T_total, prev


def estimate_hole_centers(points: np.ndarray, k: int = 4, max_iter: int = 40) -> np.ndarray:
    idx = RNG.choice(len(points), size=k, replace=False)
    cent = points[idx].copy()
    for _ in range(max_iter):
        dist2 = ((points[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        lab = np.argmin(dist2, axis=1)
        new_cent = []
        for i in range(k):
            sel = points[lab == i]
            new_cent.append(sel.mean(axis=0) if len(sel) else cent[i])
        new_cent = np.asarray(new_cent)
        if np.linalg.norm(new_cent - cent) < 1e-4:
            break
        cent = new_cent
    return cent


def best_center_permutation_transform(
    scan_centers: np.ndarray,
    cad_centers: np.ndarray,
    cloud_scan: np.ndarray | None = None,
    cad_surface: np.ndarray | None = None,
) -> np.ndarray:
    best_T = np.eye(4)
    best_err = np.inf
    tree = cKDTree(cad_surface) if cad_surface is not None else None
    for perm in itertools.permutations(range(len(cad_centers))):
        dst = cad_centers[list(perm)]
        T = rigid_transform_weighted(scan_centers, dst, np.ones(len(scan_centers)))
        moved = apply_T(scan_centers, T)
        err_centers = float(np.sqrt(np.mean(np.sum((moved - dst) ** 2, axis=1))))
        err = err_centers
        if cloud_scan is not None and tree is not None:
            moved_cloud = apply_T(cloud_scan, T)
            ds, _ = tree.query(moved_cloud, k=1)
            k_keep = max(200, int(0.25 * len(ds)))
            keep = np.argpartition(ds, k_keep - 1)[:k_keep]
            err += float(np.sqrt(np.mean(ds[keep] ** 2)))
        if err < best_err:
            best_err = err
            best_T = T
    return best_T


def align_baseline_icp(
    cloud_scan: np.ndarray,
    cad_surface: np.ndarray,
) -> tuple[np.ndarray, float]:
    T0 = np.eye(4)
    T0[:3, 3] = cad_surface.mean(0) - cloud_scan.mean(0)
    moved = apply_T(cloud_scan, T0)
    T_icp, rmse = icp_basic(moved, cad_surface, max_iter=50)
    return T_icp @ T0, rmse


def align_scan_to_cad_robust(
    cloud_scan: np.ndarray,
    cloud_scan_holes: np.ndarray,
    cad_surface: np.ndarray,
    cad_holes: np.ndarray,
    trim_ratio: float = 0.72,
    datum_w: float = 8.0,
    max_iter: int = 45,
) -> tuple[np.ndarray, dict]:
    """
    Datum-driven coarse alignment + robust weighted trimmed ICP:
    - Coarse from Bohrungen centers (all permutations tested).
    - Fine from trimmed surface correspondences + heavy datum constraints.
    """
    cad_centers = cad_hole_centers()
    scan_centers = estimate_hole_centers(cloud_scan_holes, k=len(cad_centers))
    T_coarse = best_center_permutation_transform(
        scan_centers, cad_centers, cloud_scan=cloud_scan, cad_surface=cad_surface
    )

    src_s = apply_T(cloud_scan, T_coarse)
    src_h = apply_T(cloud_scan_holes, T_coarse)
    T_total = T_coarse.copy()
    tree = cKDTree(cad_surface)
    tree_h = cKDTree(cad_holes)
    prev_rmse = np.inf
    kept = 0
    surf_rmse = np.inf
    hole_rmse = np.inf

    for _ in range(max_iter):
        d_surf, i_surf = tree.query(src_s, k=1)
        tgt_s = cad_surface[i_surf]
        k_keep = max(200, int(trim_ratio * len(d_surf)))
        keep_idx = np.argpartition(d_surf, k_keep - 1)[:k_keep]
        kept = len(keep_idx)

        src_s_keep = src_s[keep_idx]
        tgt_s_keep = tgt_s[keep_idx]
        w_s = np.ones(len(src_s_keep))

        _, i_h = tree_h.query(src_h, k=1)
        tgt_h = cad_holes[i_h]
        w_h = np.full(len(src_h), datum_w)

        src_all = np.vstack([src_s_keep, src_h])
        tgt_all = np.vstack([tgt_s_keep, tgt_h])
        w_all = np.concatenate([w_s, w_h])

        step = rigid_transform_weighted(src_all, tgt_all, w_all)
        T_total = step @ T_total
        src_s = apply_T(cloud_scan, T_total)
        src_h = apply_T(cloud_scan_holes, T_total)

        surf_rmse = float(np.sqrt(np.mean(d_surf[keep_idx] ** 2)))
        hole_rmse = float(np.sqrt(np.mean(np.sum((src_h - tgt_h) ** 2, axis=1))))
        if abs(prev_rmse - surf_rmse) < 1e-6:
            break
        prev_rmse = surf_rmse

    metrics = {
        "hole_rmse_mm": hole_rmse,
        "surface_trimmed_rmse_mm": surf_rmse,
        "trim_ratio": trim_ratio,
        "datum_weight": datum_w,
        "surface_points_kept": kept,
    }
    return T_total, metrics


def evaluate_alignment(cloud: np.ndarray, holes: np.ndarray, cad_surface: np.ndarray, cad_holes: np.ndarray) -> tuple[float, float]:
    ds, _ = cKDTree(cad_surface).query(cloud, k=1)
    dh, ih = cKDTree(cad_holes).query(holes, k=1)
    _ = ih
    return float(np.sqrt(np.mean(ds**2))), float(np.sqrt(np.mean(dh**2)))


def trusted_band_refine(
    cloud_scan: np.ndarray,
    T_init: np.ndarray,
    cad_surface: np.ndarray,
    cad_normals: np.ndarray,
    z_max: float = 22.5,
) -> tuple[np.ndarray, float]:
    moved = apply_T(cloud_scan, T_init)
    mask = moved[:, 2] <= z_max
    if int(mask.sum()) < 400:
        return T_init, np.inf
    T_refined, rmse = icp_point_to_plane(
        cloud_scan[mask],
        cad_surface,
        cad_normals,
        T_init=T_init,
        max_iter=35,
        tol=1e-7,
        trim_ratio=0.82,
    )
    return T_refined, rmse


def transform_error_mm_deg(T_est: np.ndarray, T_true: np.ndarray) -> tuple[float, float]:
    T_err = T_est @ np.linalg.inv(T_true)
    t_err = float(np.linalg.norm(T_err[:3, 3]))
    R = T_err[:3, :3]
    val = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    ang = float(np.rad2deg(np.arccos(val)))
    return t_err, ang


# ---------------------------------------------------------------------------
# Placement: worn envelope ∩ avoid Bohrungen
# ---------------------------------------------------------------------------

def clears_bohrungen(pts: np.ndarray, clearance: float = HOLE_CLEARANCE) -> bool:
    """True if all probe points stay outside every mounting hole (+ clearance)."""
    for b in BOHRUNGEN:
        xy = np.asarray(b["xy"])
        r = b["radius"] + clearance
        # only constrain within plate height band
        in_band = (pts[:, 2] >= HOLE_Z0 - 1) & (pts[:, 2] <= 24.0)
        dxy = np.linalg.norm(pts[in_band, :2] - xy, axis=1)
        if np.any(dxy < r):
            return False
    return True


def part_contained(part: trimesh.Trimesh, stock: trimesh.Trimesh, clearance: float = 0.5, n_probe: int = 500):
    pts, _ = trimesh.sample.sample_surface(part, n_probe)
    c = part.centroid
    pts = c + (pts - c) * 0.85
    bounds = stock.bounds.copy()
    bounds[0] += clearance
    bounds[1] -= clearance
    inside = np.all((pts >= bounds[0]) & (pts <= bounds[1]), axis=1)
    frac = float(inside.mean())
    if frac < 0.99:
        return False, frac - 1.0, pts
    if not clears_bohrungen(pts):
        return False, -2.0, pts  # collision with Bohrung
    return True, frac, pts


def search_placements(part: trimesh.Trimesh, stock: trimesh.Trimesh, n_trans: int = 6, n_yaw: int = 6):
    sb, pb = stock.bounds, part.bounds
    part_size = pb[1] - pb[0]
    if np.any((sb[1] - sb[0]) - part_size < 0):
        return []

    xs = np.linspace(sb[0, 0] + part_size[0] / 2 + 2, sb[1, 0] - part_size[0] / 2 - 2, n_trans)
    ys = np.linspace(sb[0, 1] + part_size[1] / 2 + 2, sb[1, 1] - part_size[1] / 2 - 2, n_trans)
    zs = np.linspace(sb[0, 2] + part_size[2] / 2 + 1, min(sb[1, 2], 20) - part_size[2] / 2, 4)
    yaws = np.linspace(0, np.pi, n_yaw, endpoint=False)

    hits = []
    base = part.copy()
    for yaw in yaws:
        R = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
        for x in xs:
            for y in ys:
                for z in zs:
                    cand = base.copy()
                    cand.apply_transform(R)
                    cand.apply_translation(np.array([x, y, z]) - cand.centroid)
                    ok, margin, _ = part_contained(cand, stock)
                    if ok:
                        T = np.eye(4)
                        T[:3, :3] = R[:3, :3]
                        T[:3, 3] = np.array([x, y, z]) - (R[:3, :3] @ base.centroid)
                        hits.append(
                            {
                                "yaw_deg": float(np.rad2deg(yaw)),
                                "centroid": [float(x), float(y), float(z)],
                                "margin_mm": float(margin),
                                "clears_bohrungen": True,
                                "T": T.tolist(),
                            }
                        )
    hits.sort(key=lambda h: h["margin_mm"], reverse=True)
    return hits


# ---------------------------------------------------------------------------
# Viz / IO
# ---------------------------------------------------------------------------

def save_cloud_ply(path: Path, pts: np.ndarray) -> None:
    trimesh.points.PointCloud(pts).export(path)


def plot_overview(
    original,
    worn,
    hole_meshes,
    aligned_cloud,
    hole_cloud_aligned,
    cad_holes,
    placed_part,
    out_path: Path,
):
    fig = plt.figure(figsize=(13, 4.2))

    def draw_mesh(ax, mesh, color, alpha=0.35):
        v, f = mesh.vertices, mesh.faces
        ax.plot_trisurf(
            v[:, 0], v[:, 1], v[:, 2], triangles=f,
            color=color, alpha=alpha, linewidth=0.02, edgecolor="none", shade=True,
        )

    def style(ax, title):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_box_aspect([80, 40, 50])

    # 1) CAD with Bohrungen
    ax1 = fig.add_subplot(131, projection="3d")
    draw_mesh(ax1, original, "#4c78a8", 0.3)
    for hm in hole_meshes:
        draw_mesh(ax1, hm, "#f58518", 0.9)
    ax1.scatter(cad_holes[:, 0], cad_holes[:, 1], cad_holes[:, 2], c="#ffbf00", s=8, label="hole axes")
    style(ax1, "1) CAD: solid + Bohrungen (datums)")

    # 2) Worn scan aligned — envelope from scan, holes from CAD
    ax2 = fig.add_subplot(132, projection="3d")
    draw_mesh(ax2, worn, "#54a24b", 0.25)
    s = aligned_cloud[:: max(1, len(aligned_cloud) // 1200)]
    ax2.scatter(s[:, 0], s[:, 1], s[:, 2], s=1, c="#444", alpha=0.45)
    hr = hole_cloud_aligned[:: max(1, len(hole_cloud_aligned) // 200)]
    ax2.scatter(hr[:, 0], hr[:, 1], hr[:, 2], s=6, c="#f58518", alpha=0.9)
    for hm in hole_meshes:
        draw_mesh(ax2, hm, "#f58518", 0.35)
    style(ax2, "2) Align: scan wear ↔ CAD datums + robust ICP")

    # 3) New Teil inside scrap, clearing holes
    ax3 = fig.add_subplot(133, projection="3d")
    draw_mesh(ax3, worn, "#54a24b", 0.25)
    for hm in hole_meshes:
        draw_mesh(ax3, hm, "#f58518", 0.35)
    if placed_part is not None:
        draw_mesh(ax3, placed_part, "#e4572e", 0.95)
    style(ax3, "3) Place new Teil ⊂ scrap, ⊥ holes")

    fig.suptitle("Datum-first robust alignment + stock-aware placement", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=== Stock recovery PoC — Bohrungen (CAD) + wear (scan) ===")

    original, original_vol, hole_meshes = make_original_tool()
    worn, worn_vol = make_worn_stock()
    candidate = make_candidate_part()
    cad_holes = cad_hole_landmarks()

    print(f"Bohrungen (CAD): {len(BOHRUNGEN)} mounting holes Ø{[2*b['radius'] for b in BOHRUNGEN]} mm")
    print(f"original volume ≈ {original_vol:.1f} mm³")
    print(f"worn volume     ≈ {worn_vol:.1f} mm³  (−{100*(1-worn_vol/original_vol):.1f}%)")

    # Synthetic scan: worn surface + fitted hole-axis points, then misalign
    cloud_true = sample_cloud(worn, 9000)
    holes_true = sample_hole_axis_points()
    T_scan = random_rigid()
    cloud_scan = apply_T(cloud_true, T_scan)
    holes_scan = apply_T(holes_true, T_scan)

    # Align against CAD nominal surface (not worn target), with baseline and robust modes
    cad_surface = sample_cloud(original, 14000)
    cad_normals = estimate_normals(cad_surface, k=24)
    T_base, rmse_base = align_baseline_icp(cloud_scan, cad_surface)
    cloud_aligned_base = apply_T(cloud_scan, T_base)
    holes_aligned_base = apply_T(holes_scan, T_base)
    _, base_hole_rmse = evaluate_alignment(cloud_aligned_base, holes_aligned_base, cad_surface, cad_holes)

    robust_trials = []
    for trim_ratio in (0.65, 0.72, 0.8):
        for datum_w in (8.0, 12.0, 18.0):
            T_try, m_try = align_scan_to_cad_robust(
                cloud_scan, holes_scan, cad_surface, cad_holes, trim_ratio=trim_ratio, datum_w=datum_w
            )
            score = m_try["surface_trimmed_rmse_mm"] + 0.9 * m_try["hole_rmse_mm"]
            robust_trials.append((score, T_try, m_try))

    robust_trials.sort(key=lambda x: x[0])
    _, T_robust, robust = robust_trials[0]
    T_robust, trusted_rmse = trusted_band_refine(
        cloud_scan, T_robust, cad_surface, cad_normals, z_max=22.5
    )
    cloud_rob = apply_T(cloud_scan, T_robust)
    holes_rob = apply_T(holes_scan, T_robust)
    surf_rob, hole_rob = evaluate_alignment(cloud_rob, holes_rob, cad_surface, cad_holes)

    # Direct point-to-plane refinement from baseline initialization.
    T_p2p = T_base.copy()
    T_p2p, p2plane_rmse = icp_point_to_plane(
        cloud_scan, cad_surface, cad_normals, T_init=T_p2p, max_iter=45, tol=1e-7, trim_ratio=0.85
    )
    cloud_p2p = apply_T(cloud_scan, T_p2p)
    holes_p2p = apply_T(holes_scan, T_p2p)
    surf_p2p, hole_p2p = evaluate_alignment(cloud_p2p, holes_p2p, cad_surface, cad_holes)

    # Pick final by weighted objective (surface + datum consistency).
    score_rob = surf_rob + 0.8 * hole_rob
    score_p2p = surf_p2p + 0.8 * hole_p2p
    if score_p2p <= score_rob:
        T_align = T_p2p
        cloud_aligned, holes_aligned = cloud_p2p, holes_p2p
        surf_eval_best, hole_eval_best = surf_p2p, hole_p2p
        final_method = "baseline + point-to-plane ICP"
    else:
        T_align = T_robust
        cloud_aligned, holes_aligned = cloud_rob, holes_rob
        surf_eval_best, hole_eval_best = surf_rob, hole_rob
        final_method = "datum coarse + robust + point-to-plane refine"
    t_base_mm, r_base_deg = transform_error_mm_deg(T_base, np.linalg.inv(T_scan))
    t_rob_mm, r_rob_deg = transform_error_mm_deg(T_align, np.linalg.inv(T_scan))
    print(f"baseline surface RMSE: {rmse_base:.4f} mm")
    print(f"baseline datum RMSE:   {base_hole_rmse:.4f} mm")
    print(f"baseline pose error:   {t_base_mm:.4f} mm, {r_base_deg:.4f} deg")
    print(f"final surface RMSE:    {surf_eval_best:.4f} mm")
    print(f"final datum RMSE:      {hole_eval_best:.4f} mm")
    print(f"final pose error:      {t_rob_mm:.4f} mm, {r_rob_deg:.4f} deg")
    print(f"final alignment method: {final_method}")

    hits = search_placements(candidate, worn)
    print(f"feasible placements (in scrap ∧ clear of Bohrungen): {len(hits)}")

    placed = None
    best = None
    if hits:
        best = hits[0]
        placed = candidate.copy()
        placed.apply_transform(np.array(best["T"]))
        print(
            f"best pose: yaw={best['yaw_deg']:.1f}°, centroid={best['centroid']}, "
            f"score={best['margin_mm']:.3f}"
        )
    else:
        print("WARNING: no feasible placement")

    # Exports
    original.export(OUT / "01_original_cad.stl")
    worn.export(OUT / "02_worn_stock.stl")
    candidate.export(OUT / "03_candidate_part.stl")
    if placed is not None:
        placed.export(OUT / "04_candidate_placed.stl")
    # hole tubes alone
    holes_all = trimesh.util.concatenate(hole_meshes)
    holes_all.export(OUT / "05_bohrungen_cad.stl")

    save_cloud_ply(OUT / "cloud_scan_misaligned.ply", cloud_scan)
    save_cloud_ply(OUT / "cloud_scan_aligned.ply", cloud_aligned)
    save_cloud_ply(OUT / "cloud_hole_axes_aligned.ply", holes_aligned)
    save_cloud_ply(OUT / "cloud_scan_aligned_baseline.ply", cloud_aligned_base)
    with (OUT / "cloud_scan_aligned.asc").open("w") as f:
        for p in cloud_aligned[::5]:
            f.write(f"{p[0]:.6f};{p[1]:.6f};{p[2]:.6f}\n")

    report = {
        "units": "mm",
        "concept": {
            "cad_provides": "exact Bohrungen / mounting datums + nominal solid",
            "scan_provides": "real worn envelope (remaining stock)",
            "placement_needs_both": (
                "new Teil must lie inside scan envelope and clear CAD hole volumes"
            ),
        },
        "bohrungen": BOHRUNGEN,
        "hole_clearance_mm": HOLE_CLEARANCE,
        "original_volume_mm3": original_vol,
        "worn_volume_mm3": worn_vol,
        "material_lost_pct": float(100 * (1 - worn_vol / original_vol)),
        "baseline_alignment": {
            "surface_rmse_mm": rmse_base,
            "datum_rmse_mm": base_hole_rmse,
            "pose_translation_error_mm": t_base_mm,
            "pose_rotation_error_deg": r_base_deg,
            "method": "centroid init + plain ICP",
        },
        "robust_alignment": {
            "surface_trimmed_rmse_mm": robust["surface_trimmed_rmse_mm"],
            "datum_rmse_mm": robust["hole_rmse_mm"],
            "surface_eval_rmse_mm": surf_eval_best,
            "datum_eval_rmse_mm": hole_eval_best,
            "trim_ratio": robust["trim_ratio"],
            "datum_weight": robust["datum_weight"],
            "surface_points_kept": robust["surface_points_kept"],
            "point_to_plane_refine_rmse_mm": trusted_rmse,
            "pose_translation_error_mm": t_rob_mm,
            "pose_rotation_error_deg": r_rob_deg,
            "method": "datum-permutation coarse + weighted trimmed ICP + point-to-plane refine",
        },
        "point_to_plane_from_baseline": {
            "point_to_plane_rmse_mm": p2plane_rmse,
            "surface_eval_rmse_mm": surf_p2p,
            "datum_eval_rmse_mm": hole_p2p,
            "method": "plain point-to-plane ICP initialized from baseline",
        },
        "final_selected_method": final_method,
        "n_feasible_placements": len(hits),
        "best_placement": best,
        "next_steps": [
            "Detect real hole circles in GOM cloud (RANSAC cylinders/circles)",
            "Register to STEP hole axes from Spiegeleinsatz CAD",
            "Switch fine stage to point-to-plane residuals with normal consistency",
            "Use worn envelope SDF for strict containment before CAM",
        ],
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    plot_overview(
        original, worn, hole_meshes, cloud_aligned, holes_aligned, cad_holes, placed,
        OUT / "overview.png",
    )
    print(f"\nWrote → {OUT}")


if __name__ == "__main__":
    main()
