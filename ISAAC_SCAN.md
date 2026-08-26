# Isaac Sim · escaneo sintético de la pieza gastada

## Idea en simple

Isaac Sim puede hacer de **escáner 3D virtual**:

1. Metes la pieza gastada (`02_worn_stock.stl`) en una escena.
2. Pones cámaras de profundidad alrededor (como orbitar un GOM).
3. Isaac genera una **nube de puntos**.
4. Esa nube la usamos en el pipeline de alineación (scan ↔ CAD).

Así no dependes todavía del escáner real para probar el algoritmo.

## Script listo

`isaac_scan_worn.py`

Salida esperada:

- `out/isaac_scan/worn_isaac_scan.ply`
- `out/isaac_scan/worn_isaac_scan.asc`
- `out/isaac_scan/isaac_scan_report.json`

## Cómo correrlo (importante)

### Opción A — Headless (recomendada cuando la GPU esté libre)

El contenedor `isaac-sim` ya monta `/home/highendpc`, así que el script se ve dentro.

```bash
# 1) Si Isaac GUI está abierto y monopoliza la GPU, ciérralo o detén el proceso Kit principal.
# 2) Luego:
docker exec -it isaac-sim bash -lc \
  '/isaac-sim/python.sh /home/highendpc/Franco/3dscanner/poc_stock_recovery/isaac_scan_worn.py --views 8 --resolution 512'
```

Con ventana:

```bash
docker exec -it isaac-sim bash -lc \
  '/isaac-sim/python.sh /home/highendpc/Franco/3dscanner/poc_stock_recovery/isaac_scan_worn.py --gui --views 8'
```

### Opción B — Desde el Script Editor de Isaac (GUI ya abierta)

1. Abre Isaac Sim (el que ya tienes healthy).
2. Window → Script Editor.
3. Abre / corre `isaac_scan_worn.py`.
4. Así reutiliza la sesión que **ya tiene** la GPU.

## Estado actual en esta PC

Probamos `docker exec ... python.sh isaac_scan_worn.py` y falló con:

- `NVML_ERROR_UNKNOWN`
- `Failed to create any GPU devices`
- `no CUDA-capable device is detected`

Eso **no** significa que Isaac no sirva. Significa que **este segundo proceso** no pudo tomar la GPU (muy típico si el Isaac principal del contenedor ya la está usando, o si el runtime NVIDIA del contenedor está en mal estado).

Chequea en el host:

```bash
nvidia-smi
```

Si ves el proceso de Kit/Isaac usando VRAM, libera esa sesión y vuelve a lanzar el script headless.

## Después del scan

Cuando tengas `worn_isaac_scan.ply` / `.asc`:

```bash
python3 view_clouds.py out/isaac_scan/worn_isaac_scan.ply --no-open
# y luego alimentar el alineamiento con esa nube en vez de la sintética de pipeline.py
```

## Fallback sin Isaac (si la GPU sigue bloqueada)

Podemos simular un “scan” por raycasting CPU sobre el STL (menos realista que Isaac, pero útil para seguir el pipeline). Dime y lo dejo también.
