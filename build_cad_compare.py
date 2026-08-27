#!/usr/bin/env python3
"""Generate CAD/worn STLs + side-by-side HTML with wear preset picker (file:// safe)."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from pipeline import OUT, WEAR_DEFAULT_PRESET, WEAR_PRESETS, make_original_tool, make_worn_stock

ROOT = Path(__file__).resolve().parent
HTML_OUT_ES = OUT / "CAD_COMPARE.html"
HTML_OUT_EN = ROOT / "CAD_COMPARE.html"

# English UI strings for the public viewer (repo root)
PRESET_EN: dict[str, dict[str, str]] = {
    "kanten": {
        "label": "Edges + faces + corner",
        "desc": "Plate: edge wear, face scallops, corner chunk, and partial hole damage",
    },
    "light": {
        "label": "Light (faces + edges)",
        "desc": "Soft edge wear plus light scallops on faces and hole rims",
    },
    "corner_stone": {
        "label": "Corner chunk (stone-like)",
        "desc": "Large irregular break at a top corner + partial hole wear",
    },
    "mixed": {
        "label": "Mixed (everything)",
        "desc": "Plate + shank + holes with irregular wear (no uniform rings)",
    },
}


def mesh_to_b64(mesh) -> str:
    buf = io.BytesIO()
    mesh.export(buf, file_type="stl")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_variant(preset: str, original, vol_orig_mesh: float) -> dict:
    worn, vol_worn = make_worn_stock(preset=preset)
    wear_pct = 100.0 * max(0.0, 1.0 - vol_worn / vol_orig_mesh)
    meta_path = OUT / "wear_synthesis.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    cfg = WEAR_PRESETS[preset]
    en = PRESET_EN.get(preset, {})
    return {
        "preset": preset,
        "label": cfg["label"],
        "desc": cfg["desc"],
        "label_en": en.get("label", cfg["label"]),
        "desc_en": en.get("desc", cfg["desc"]),
        "stl_b64": mesh_to_b64(worn),
        "vol_worn": vol_worn,
        "wear_pct": wear_pct,
        "n_cutters": meta.get("n_cutters_total", 0),
        "n_chips_plate": meta.get("n_chips_plate", 0),
        "n_chips_shank": meta.get("n_chips_shank", 0),
        "n_face_patches": meta.get("n_face_patches", 0),
        "corner": meta.get("corner_stone_at"),
    }


def _payload(variants: dict, vol_orig_mesh: float, default_preset: str, original_b64: str, holes_b64: str, lang: str) -> dict:
    use_en = lang == "en"
    return {
        "original": original_b64,
        "holes": holes_b64,
        "default_preset": default_preset,
        "vol_orig": vol_orig_mesh,
        "variants": {
            k: {
                "label": v["label_en"] if use_en else v["label"],
                "desc": v["desc_en"] if use_en else v["desc"],
                "wear_pct": v["wear_pct"],
                "vol_worn": v["vol_worn"],
                "n_cutters": v["n_cutters"],
                "n_chips_plate": v["n_chips_plate"],
                "n_chips_shank": v["n_chips_shank"],
                "n_face_patches": v["n_face_patches"],
                "corner": v["corner"],
                "stl": v["stl_b64"],
            }
            for k, v in variants.items()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build CAD compare HTML + STLs")
    ap.add_argument(
        "--export-preset",
        default=WEAR_DEFAULT_PRESET,
        choices=list(WEAR_PRESETS.keys()),
        help="Preset written to 02_worn_stock.stl (Isaac / loop)",
    )
    args = ap.parse_args()

    original, vol_analytical, hole_meshes = make_original_tool()
    vol_orig_mesh = float(abs(original.volume))
    import trimesh

    holes = trimesh.util.concatenate(hole_meshes)

    variants: dict[str, dict] = {}
    for preset in WEAR_PRESETS:
        print(f"  preset {preset}…")
        variants[preset] = build_variant(preset, original, vol_orig_mesh)

    worn_export, _ = make_worn_stock(preset=args.export_preset)

    stl_orig = OUT / "01_original_cad.stl"
    stl_worn = OUT / "02_worn_stock.stl"
    stl_holes = OUT / "05_bohrungen_cad.stl"
    original.export(stl_orig)
    worn_export.export(stl_worn)
    holes.export(stl_holes)

    compare_meta = {
        "original_vol_mm3": vol_orig_mesh,
        "original_vol_analytical_mm3": vol_analytical,
        "export_preset": args.export_preset,
        "variants": {
            k: {
                "label": v["label_en"],
                "wear_pct": v["wear_pct"],
                "vol_worn": v["vol_worn"],
                "corner": v["corner"],
            }
            for k, v in variants.items()
        },
    }
    (OUT / "cad_compare_meta.json").write_text(json.dumps(compare_meta, indent=2))

    orig_b64 = mesh_to_b64(original)
    holes_b64 = mesh_to_b64(holes)

    # Local Spanish viewer (gitignored under out/)
    html_es = HTML_TEMPLATE_ES.replace(
        "{{PAYLOAD_JSON}}", json.dumps(_payload(variants, vol_orig_mesh, args.export_preset, orig_b64, holes_b64, "es"))
    )
    HTML_OUT_ES.write_text(html_es)

    # English viewer at repo root (tracked)
    html_en = HTML_TEMPLATE_EN.replace(
        "{{PAYLOAD_JSON}}", json.dumps(_payload(variants, vol_orig_mesh, args.export_preset, orig_b64, holes_b64, "en"))
    )
    HTML_OUT_EN.write_text(html_en)

    print(f"STLs → {stl_orig.name} , {stl_worn.name} (preset={args.export_preset})")
    print(f"Variants embedded: {', '.join(WEAR_PRESETS.keys())}")
    print(f"HTML (ES, local) → {HTML_OUT_ES}  ({HTML_OUT_ES.stat().st_size // 1024} KB)")
    print(f"HTML (EN, repo)  → {HTML_OUT_EN}  ({HTML_OUT_EN.stat().st_size // 1024} KB)")


_CSS = r'''
  :root { --bg:#0b0d10; --panel:#151a21; --ink:#e8edf2; --muted:#8b97a8; --cyan:#3ecfcf; --amber:#e8a317; --line:rgba(255,255,255,.08); }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Outfit,sans-serif;background:var(--bg);color:var(--ink);min-height:100vh;padding:20px 24px 32px;
    background-image:radial-gradient(ellipse 60% 40% at 20% 0%,rgba(62,207,207,.1),transparent 50%),radial-gradient(ellipse 50% 40% at 80% 0%,rgba(232,163,23,.1),transparent 50%)}
  h1{font-family:"Bebas Neue",sans-serif;font-size:clamp(2rem,4vw,3rem);letter-spacing:.04em}
  h1 span{color:var(--cyan)} h1 em{color:var(--amber);font-style:normal}
  .lead{color:var(--muted);margin:8px 0 14px;max-width:72ch;line-height:1.5}
  .presets{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
  .preset-btn{font-family:"IBM Plex Mono",monospace;font-size:.68rem;padding:10px 12px;background:var(--panel);border:1px solid var(--line);
    color:var(--muted);cursor:pointer;text-align:left;min-width:140px;transition:.15s border-color,.15s color}
  .preset-btn:hover{border-color:rgba(62,207,207,.35);color:var(--ink)}
  .preset-btn.active{border-color:var(--amber);color:var(--amber);box-shadow:0 0 0 1px rgba(232,163,23,.25) inset}
  .preset-btn b{display:block;color:var(--ink);font-size:.72rem;margin-bottom:3px}
  .preset-btn.active b{color:var(--amber)}
  .stats{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:14px}
  .pill{font-family:"IBM Plex Mono",monospace;font-size:.72rem;padding:8px 12px;background:var(--panel);border:1px solid var(--line)}
  .pill b{color:var(--cyan)} .pill.warn b{color:var(--amber)}
  .split{display:grid;grid-template-columns:1fr 1fr;gap:14px;min-height:520px}
  @media(max-width:900px){.split{grid-template-columns:1fr}}
  .pane{background:var(--panel);border:1px solid var(--line);display:flex;flex-direction:column;position:relative}
  .pane::before{content:"";position:absolute;top:0;left:0;right:0;height:2px}
  .pane.left::before{background:linear-gradient(90deg,var(--cyan),transparent)}
  .pane.right::before{background:linear-gradient(90deg,var(--amber),transparent)}
  .pane-head{padding:12px 14px 8px;font-family:"IBM Plex Mono",monospace;font-size:.7rem;letter-spacing:.12em;text-transform:uppercase}
  .pane.left .pane-head{color:var(--cyan)} .pane.right .pane-head{color:var(--amber)}
  .pane-head small{display:block;color:var(--muted);text-transform:none;letter-spacing:0;margin-top:4px;font-size:.78rem}
  canvas.view{width:100%;flex:1;min-height:460px;display:block;background:#0c1015;cursor:grab}
  canvas.view:active{cursor:grabbing}
  .foot{margin-top:14px;color:var(--muted);font-size:.85rem}
  code{color:var(--cyan);font-family:"IBM Plex Mono",monospace;font-size:.8rem}
  .hint{font-size:.75rem;color:var(--muted);margin-top:6px}
  #presetDesc{color:var(--muted);font-size:.85rem;margin-bottom:8px;min-height:1.2em}
'''

_JS_CORE = r'''
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

const payload = JSON.parse(document.getElementById("payload").textContent);
let currentPreset = payload.default_preset;

function b64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8.buffer;
}

function setupScene(canvas, opts) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x0c1015, 1);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 2000);
  camera.position.set(120, 90, 130);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.target.set(0, 22, 0);
  scene.add(new THREE.AmbientLight(0xb0c0d0, 0.55));
  const key = new THREE.DirectionalLight(0xffffff, 1.0);
  key.position.set(60, 80, 40);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x88aacc, 0.35);
  fill.position.set(-40, 30, -50);
  scene.add(fill);
  scene.add(new THREE.GridHelper(100, 10, 0x2a3340, 0x1a222c));

  const loader = new STLLoader();
  const root = new THREE.Group();
  scene.add(root);

  function setMesh(b64, color, holesB64) {
    while (root.children.length) root.remove(root.children[0]);
    const geo = loader.parse(b64ToArrayBuffer(b64));
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color, metalness: 0.65, roughness: 0.38,
    }));
    mesh.rotation.x = -Math.PI / 2;
    root.add(mesh);
    if (holesB64) {
      const hg = loader.parse(b64ToArrayBuffer(holesB64));
      hg.computeVertexNormals();
      const holes = new THREE.Mesh(hg, new THREE.MeshStandardMaterial({
        color: 0xe8a317, metalness: 0.3, roughness: 0.5,
        transparent: true, opacity: 0.85, emissive: 0x442200, emissiveIntensity: 0.25,
      }));
      holes.rotation.x = -Math.PI / 2;
      root.add(holes);
    }
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();
  (function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
  return { controls, camera, setMesh };
}

const c1 = setupScene(document.getElementById("viewOrig"), {});
c1.setMesh(payload.original, 0x4a7a9a, null);

const c2 = setupScene(document.getElementById("viewWorn"), {});
'''

HTML_TEMPLATE_EN = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Original CAD vs worn stock · presets</title>
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=IBM+Plex+Mono:wght@400;600&family=Outfit:wght@300;500;700&display=swap" rel="stylesheet" />
<style>
''' + _CSS + r'''
</style>
</head>
<body>
<h1><span>01 ORIGINAL</span> · <em>02 WORN</em></h1>
<p class="lead">Pick a <strong>wear preset</strong>. All variants start from the same CAD.
Plate faces get scalloped patches; <code>corner_stone</code> bites a top corner
(±40, ±20, 28). Mounting holes are real through-holes in both meshes.</p>

<div class="presets" id="presetBar"></div>
<p id="presetDesc"></p>

<div class="stats" id="statsBar"></div>

<div class="split">
  <div class="pane left">
    <div class="pane-head">Nominal CAD · real mounting holes<small>Plate 80×40×28 · 4 through-holes · shank Ø16</small></div>
    <canvas class="view" id="viewOrig"></canvas>
  </div>
  <div class="pane right">
    <div class="pane-head" id="wornHead">Worn stock · same holes<small id="wornSub"></small></div>
    <canvas class="view" id="viewWorn"></canvas>
  </div>
</div>
<p class="hint">Synced orbit · zoom into plate faces, edges, holes, or the broken corner</p>
<p class="foot"><code>python3 build_cad_compare.py --export-preset mixed</code> · <code>WEAR_SYNTHESIS.md</code></p>

<script type="application/json" id="payload">{{PAYLOAD_JSON}}</script>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
''' + _JS_CORE + r'''
function applyPreset(id) {
  const v = payload.variants[id];
  if (!v) return;
  currentPreset = id;
  c2.setMesh(v.stl, 0x7a5a3a, null);
  document.getElementById("presetDesc").textContent = v.desc;
  document.getElementById("wornSub").textContent = v.label;
  document.getElementById("statsBar").innerHTML = `
    <div class="pill">Original <b>${payload.vol_orig.toFixed(0)}</b> mm³</div>
    <div class="pill warn">Worn <b>${v.vol_worn.toFixed(0)}</b> mm³</div>
    <div class="pill warn">Wear <b>−${v.wear_pct.toFixed(2)}%</b></div>
    <div class="pill">Cutters <b>${v.n_cutters}</b></div>
    <div class="pill">Plate <b>${v.n_chips_plate || 0}</b> chips</div>
    <div class="pill">Faces <b>${v.n_face_patches || 0}</b> scallops</div>
    <div class="pill">Shank <b>${v.n_chips_shank || 0}</b> chips</div>
    <div class="pill"><code>${id}</code></div>
    ${v.corner ? `<div class="pill warn">Corner <b>[${v.corner.map(x=>x.toFixed(0)).join(", ")}]</b></div>` : ""}
  `;
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.preset === id);
  });
}

const bar = document.getElementById("presetBar");
for (const [id, v] of Object.entries(payload.variants)) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "preset-btn" + (id === payload.default_preset ? " active" : "");
  btn.dataset.preset = id;
  btn.innerHTML = `<b>${v.label}</b>${id}`;
  btn.onclick = () => applyPreset(id);
  bar.appendChild(btn);
}
applyPreset(payload.default_preset);

let syncing = false;
function sync(from, to) {
  from.controls.addEventListener("change", () => {
    if (syncing) return;
    syncing = true;
    to.camera.position.copy(from.camera.position);
    to.controls.target.copy(from.controls.target);
    to.camera.updateProjectionMatrix();
    syncing = false;
  });
}
sync(c1, c2);
sync(c2, c1);
</script>
</body>
</html>
'''

HTML_TEMPLATE_ES = r'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CAD original vs gastado · presets</title>
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=IBM+Plex+Mono:wght@400;600&family=Outfit:wght@300;500;700&display=swap" rel="stylesheet" />
<style>
''' + _CSS + r'''
</style>
</head>
<body>
<h1><span>01 ORIGINAL</span> · <em>02 WORN</em></h1>
<p class="lead">Elige un <strong>tipo de deterioro</strong>. Todos parten del mismo CAD.
Las <strong>caras del cubo</strong> reciben mordiscos elipsoides; <code>corner_stone</code> arranca
un trozo en una esquina superior (±40, ±20, 28).</p>

<div class="presets" id="presetBar"></div>
<p id="presetDesc"></p>

<div class="stats" id="statsBar"></div>

<div class="split">
  <div class="pane left">
    <div class="pane-head">CAD nominal · Bohrungen reales<small>Placa 80×40×28 · 4 through-holes · shank Ø16</small></div>
    <canvas class="view" id="viewOrig"></canvas>
  </div>
  <div class="pane right">
    <div class="pane-head" id="wornHead">Stock gastado · mismos Bohrungen<small id="wornSub"></small></div>
    <canvas class="view" id="viewWorn"></canvas>
  </div>
</div>
<p class="hint">Orbit sincronizado · acércate a las caras del cubo, Kanten o esquina mordida</p>
<p class="foot"><code>python3 build_cad_compare.py --export-preset mixed</code> · <code>WEAR_SYNTHESIS.md</code></p>

<script type="application/json" id="payload">{{PAYLOAD_JSON}}</script>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
''' + _JS_CORE + r'''
function applyPreset(id) {
  const v = payload.variants[id];
  if (!v) return;
  currentPreset = id;
  c2.setMesh(v.stl, 0x7a5a3a, null);
  document.getElementById("presetDesc").textContent = v.desc;
  document.getElementById("wornSub").textContent = v.label;
  document.getElementById("statsBar").innerHTML = `
    <div class="pill">Original <b>${payload.vol_orig.toFixed(0)}</b> mm³</div>
    <div class="pill warn">Worn <b>${v.vol_worn.toFixed(0)}</b> mm³</div>
    <div class="pill warn">Desgaste <b>−${v.wear_pct.toFixed(2)}%</b></div>
    <div class="pill">Cortes <b>${v.n_cutters}</b></div>
    <div class="pill">Placa <b>${v.n_chips_plate || 0}</b> chips</div>
    <div class="pill">Caras <b>${v.n_face_patches || 0}</b> mordiscos</div>
    <div class="pill">Shank <b>${v.n_chips_shank || 0}</b> chips</div>
    <div class="pill"><code>${id}</code></div>
    ${v.corner ? `<div class="pill warn">Esquina <b>[${v.corner.map(x=>x.toFixed(0)).join(", ")}]</b></div>` : ""}
  `;
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.preset === id);
  });
}

const bar = document.getElementById("presetBar");
for (const [id, v] of Object.entries(payload.variants)) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "preset-btn" + (id === payload.default_preset ? " active" : "");
  btn.dataset.preset = id;
  btn.innerHTML = `<b>${v.label}</b>${id}`;
  btn.onclick = () => applyPreset(id);
  bar.appendChild(btn);
}
applyPreset(payload.default_preset);

let syncing = false;
function sync(from, to) {
  from.controls.addEventListener("change", () => {
    if (syncing) return;
    syncing = true;
    to.camera.position.copy(from.camera.position);
    to.controls.target.copy(from.controls.target);
    to.camera.updateProjectionMatrix();
    syncing = false;
  });
}
sync(c1, c2);
sync(c2, c1);
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()
