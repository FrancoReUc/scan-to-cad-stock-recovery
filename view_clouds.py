#!/usr/bin/env python3
"""
Interactive point-cloud viewer (browser).

Examples
--------
  # PoC clouds (misaligned vs aligned) — default
  python view_clouds.py

  # Real GOM scan
  python view_clouds.py --gom

  # Any ASC/PLY
  python view_clouds.py path/to/cloud.asc
  python view_clouds.py a.ply b.ply --labels before after
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
GOM = ROOT.parent / "CAD-Datein" / "Punktvolken"


def load_asc(path: Path, max_points: int = 80_000) -> np.ndarray:
    """GOM-style ASC: x;y;z per line (also accepts whitespace/comma)."""
    pts = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ").replace(";", " ")
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > max_points:
        idx = np.random.default_rng(0).choice(len(arr), max_points, replace=False)
        arr = arr[idx]
    return arr


def load_ply(path: Path, max_points: int = 80_000) -> np.ndarray:
    import trimesh

    obj = trimesh.load(path)
    if hasattr(obj, "vertices"):
        arr = np.asarray(obj.vertices, dtype=np.float64)
    else:
        arr = np.asarray(obj, dtype=np.float64)
    if len(arr) > max_points:
        idx = np.random.default_rng(0).choice(len(arr), max_points, replace=False)
        arr = arr[idx]
    return arr


def load_cloud(path: Path, max_points: int = 80_000) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".asc" or suf == ".txt" or suf == ".xyz":
        return load_asc(path, max_points)
    if suf == ".ply":
        return load_ply(path, max_points)
    raise SystemExit(f"Unsupported format: {path}")


def scatter(pts: np.ndarray, name: str, size: float = 1.2, opacity: float = 0.7):
    # color by Z for depth cue
    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        name=name,
        marker=dict(
            size=size,
            opacity=opacity,
            color=pts[:, 2],
            colorscale="Viridis",
            showscale=False,
        ),
    )


def make_figure(clouds: list[tuple[str, np.ndarray]], title: str) -> go.Figure:
    if len(clouds) == 1:
        fig = go.Figure(data=[scatter(clouds[0][1], clouds[0][0])])
        fig.update_layout(title=title)
    else:
        fig = make_subplots(
            rows=1,
            cols=len(clouds),
            specs=[[{"type": "scatter3d"}] * len(clouds)],
            subplot_titles=[n for n, _ in clouds],
        )
        for i, (name, pts) in enumerate(clouds, start=1):
            fig.add_trace(scatter(pts, name), row=1, col=i)
        fig.update_layout(title_text=title)

    fig.update_layout(
        height=700,
        margin=dict(l=0, r=0, t=60, b=0),
        scene=dict(aspectmode="data"),
        scene2=dict(aspectmode="data") if len(clouds) > 1 else None,
        scene3=dict(aspectmode="data") if len(clouds) > 2 else None,
        showlegend=True,
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="View point clouds in the browser")
    ap.add_argument("files", nargs="*", type=Path, help="ASC/PLY files")
    ap.add_argument("--gom", action="store_true", help="Open real GOM R3 scan")
    ap.add_argument("--labels", nargs="*", help="Legend labels matching files")
    ap.add_argument("--max-points", type=int, default=60_000)
    ap.add_argument("--no-open", action="store_true", help="Only write HTML")
    args = ap.parse_args()

    clouds: list[tuple[str, np.ndarray]] = []

    if args.gom:
        path = GOM / "R3_GOM_Mattiert.asc"
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        print(f"Loading GOM scan {path} …")
        pts = load_cloud(path, args.max_points)
        clouds.append((path.name, pts))
        title = f"GOM scan — {path.name} ({len(pts)} pts shown)"
        out_html = OUT / "view_gom.html"
    elif args.files:
        labels = args.labels or [p.name for p in args.files]
        for path, lab in zip(args.files, labels):
            print(f"Loading {path} …")
            clouds.append((lab, load_cloud(path, args.max_points)))
        title = "Point clouds"
        out_html = OUT / "view_custom.html"
    else:
        # Default: show the alignment challenge
        mis = OUT / "cloud_scan_misaligned.ply"
        aln = OUT / "cloud_scan_aligned.ply"
        holes = OUT / "cloud_hole_rims_aligned.ply"
        if not mis.exists():
            raise SystemExit("Run pipeline.py first (missing out/*.ply)")
        print("Loading PoC misaligned / aligned / hole rims …")
        clouds = [
            ("1) scan misaligned (challenge)", load_cloud(mis, args.max_points)),
            ("2) scan aligned to CAD frame", load_cloud(aln, args.max_points)),
        ]
        if holes.exists():
            # overlay holes on a combined third panel with aligned + holes
            al = clouds[1][1]
            ho = load_cloud(holes, min(args.max_points, 5000))
            # store holes denser color via separate figure panel
            clouds.append(("3) hole rims (Bohrungen landmarks)", ho))
        title = "Alignment challenge: before → after ICP (+ hole landmarks)"
        out_html = OUT / "view_alignment.html"

    for name, pts in clouds:
        print(f"  {name}: {len(pts)} points, bbox={pts.min(0)} … {pts.max(0)}")

    fig = make_figure(clouds, title)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html, include_plotlyjs=True)
    print(f"\nWrote {out_html}")

    if not args.no_open:
        webbrowser.open(out_html.resolve().as_uri())
        print("Opened in browser — drag to rotate, scroll to zoom.")


if __name__ == "__main__":
    main()
