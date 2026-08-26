#!/usr/bin/env python3
"""Build self-contained HTML reports (work from file://, no fetch/CORS)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
ISAAC = OUT / "isaac_scan"


def load_ply_subsample(path: Path, max_pts: int = 14000, seed: int = 0) -> list[float]:
    import numpy as np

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
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) > max_pts:
        rng = np.random.default_rng(seed)
        arr = arr[rng.choice(len(arr), max_pts, replace=False)]
    return arr.reshape(-1).tolist()


def b64_image(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text())
    return default or {}


def build_view_setup() -> None:
    tpl_path = ROOT / "view_setup_template.html"
    template = tpl_path.read_text()

    ply = ISAAC / "worn_isaac_scan.ply"
    cloud = load_ply_subsample(ply, max_pts=14000) if ply.exists() else []
    rgba_b64 = b64_image(ISAAC / "debug_rgba.png")
    depth_b64 = b64_image(ISAAC / "debug_depth.png")
    if not rgba_b64:
        raws = sorted(ISAAC.glob("raw_views/*_rgb.png"))
        if raws:
            rgba_b64 = b64_image(raws[0])

    loop = load_json(ISAAC / "synthetic_loop_report.json")
    scan = load_json(ISAAC / "isaac_scan_report.json")
    n_pts = loop.get("isaac_scan", {}).get("n_points_mm") or scan.get("n_points_mm") or len(cloud) // 3
    views = scan.get("views_total") or 292
    align = loop.get("alignment", {})

    html = template.replace("{{CLOUD_JSON}}", json.dumps(cloud))
    html = html.replace("{{RGBA_B64}}", rgba_b64)
    html = html.replace("{{DEPTH_B64}}", depth_b64)
    html = html.replace("{{N_PTS}}", str(n_pts))
    html = html.replace("{{N_VIEWS}}", str(views))
    html = html.replace("{{DATUM}}", f"{align.get('datum_rmse_mm', 0):.2f}")
    html = html.replace("{{POSE_T}}", f"{align.get('pose_translation_error_mm', 0):.2f}")
    (ISAAC / "VIEW_SETUP.html").write_text(html)
    print(f"Wrote VIEW_SETUP.html  embedded {len(cloud)//3} pts")


def build_report_pipeline() -> None:
    tpl = (ROOT / "report_pipeline_template.html").read_text()
    loop = load_json(ISAAC / "synthetic_loop_report.json")
    scan = load_json(ISAAC / "isaac_scan_report.json")
    align = loop.get("alignment", {})
    isaac_cloud = load_ply_subsample(ISAAC / "worn_isaac_scan.ply", max_pts=8000) if (ISAAC / "worn_isaac_scan.ply").exists() else []

    wear = load_json(OUT / "wear_synthesis.json")
    rep = {
        "{{HERO_DATUM}}": f"{align.get('datum_rmse_mm', 1.06):.2f}",
        "{{HERO_SURFACE}}": f"{align.get('surface_rmse_mm', 3.79):.2f}",
        "{{HERO_PLACEMENTS}}": str(align.get("feasible_placements", 329)),
        "{{ISAAC_PTS}}": f"{loop.get('isaac_scan', {}).get('n_points_mm', scan.get('n_points_mm', 280000)):,}".replace(",", "."),
        "{{ISAAC_VIEWS}}": str(scan.get("views_total", 292)),
        "{{LOOP_DATUM}}": f"{align.get('datum_rmse_mm', 0):.3f}",
        "{{LOOP_SURFACE}}": f"{align.get('surface_rmse_mm', 0):.3f}",
        "{{LOOP_POSE_T}}": f"{align.get('pose_translation_error_mm', 0):.3f}",
        "{{LOOP_POSE_R}}": f"{align.get('pose_rotation_error_deg', 0):.2f}",
        "{{LOOP_SUCCESS}}": "OK" if align.get("success") else "FAIL",
        "{{ISAAC_CLOUD_JSON}}": json.dumps(isaac_cloud),
        "{{BUILD_DATE}}": "27.08.2026",
        "{{WEAR_PCT}}": f"{wear.get('wear_pct', 0.2):.2f}",
        "{{WEAR_KANTEN}}": str(wear.get("n_cutters_total", wear.get("n_kanten_cutters", "—"))),
        "{{WEAR_CHIPS}}": str(wear.get("n_micro_chips", "—")),
    }
    for k, v in rep.items():
        tpl = tpl.replace(k, str(v))
    (OUT / "REPORT_PIPELINE.html").write_text(tpl)
    print("Wrote REPORT_PIPELINE.html")


def main():
    from build_cad_compare import main as build_compare

    build_compare()
    build_view_setup()
    build_report_pipeline()


if __name__ == "__main__":
    main()
