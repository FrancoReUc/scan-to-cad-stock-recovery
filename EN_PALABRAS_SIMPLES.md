# En palabras simples

## ¿Qué estamos haciendo?

Imagina una herramienta de acero usada. Ya no sirve para su trabajo original, pero todavía es un bloque de metal.

Queremos **fresar una pieza nueva** dentro de ese bloque.

Para eso necesitamos dos cosas:

1. **El CAD / STL** — el dibujo “perfecto” de la herramienta (incluye los **agujeros de montaje**, las Bohrungen).
2. **El scan (nube de puntos)** — cómo está *ahora* el metal gastado (cuánto material queda).

El problema: el scan y el CAD **no están en la misma pose**. Hay que **alinearlos** (ponerlos en el mismo sistema de coordenadas).

---

## ¿Por qué es difícil? (si a ojo “solo hay que rotar”)

Parece fácil, pero:

- La nube de puntos **no es una pieza limpia**: son miles de puntos con ruido.
- La zona gastada **ya no coincide** con el CAD. Si el programa intenta hacer coincidir *toda* la superficie, el desgaste **jala** el ajuste y queda mal.
- Hay **simetrías**: 4 agujeros parecidos pueden hacer que el algoritmo rote 180° y “encaje” mal sin notarlo a primera vista.
- A ojo es difícil juzgar milímetros en 3D. En máquina, 1–2 mm ya es mucho.

Por eso no basta “mirarlo”: hace falta un método automático y medible.

---

## ¿Qué hicimos nosotros (sin jerga)?

1. Generamos un ejemplo sintético (CAD + versión gastada + nube torcida a propósito).
2. Usamos los **agujeros** como referencia fuerte (normalmente siguen ahí).
3. Afinamos con un algoritmo de registro (**ICP point-to-plane**): no solo “punto con punto”, sino “punto contra la cara local” del CAD.
4. Medimos el error de tres formas:
   - ¿cuánto fallan los **agujeros**?
   - ¿cuánto falla la **superficie**?
   - (solo en el ejemplo sintético) ¿cuánto fallamos respecto al movimiento **verdadero** que nosotros mismos aplicamos?

---

## ¿Es “accurate” lo que hicimos?

**A medias — y hay que ser honestos.**

Con máscara de wear + agujeros, en las corridas que **no se voltean**:

- error en agujeros ≈ **1.08 mm** (muy estable)
- error de posición ≈ **0.9 mm**
- error de rotación ≈ **0.1°**
- éxito ≈ **60%** de los intentos (el otro 40% todavía se confunde y gira mal)

Eso **todavía no es precisión de fresado fino** (ideal ~0.1–0.5 mm), pero ya es un método medible y repetible, no “a ojo”.

El cuello de botella actual: a veces el programa elige la orientación al revés (como poner una pieza 180° mal). Hay que endurecer esa detección.

---

## Siguientes pasos (lo del roadmap, en simple)

### 1) Máscara de wear + multi-seed — **hecho / en marcha**
- **Máscara de wear:** no uses los puntos de la zona gastada para alinear. Solo agujeros + zonas que todavía se parecen al CAD.
- **Multi-seed:** no mires un solo intento. Repite 30 veces con desalineaciones distintas y mira la **media** y la **variación**. Así sabes si es estable o suerte de una corrida.

Resultados en: `out/benchmark_wear_mask.json`

### 2) RANSAC de cilindros en GOM real — **siguiente**
Hoy los “agujeros del scan” son sintéticos (los inventamos).
En datos reales hay que **detectar** los agujeros en la nube GOM.
RANSAC = método robusto para encontrar cilindros/círculos aunque haya ruido.

### 3) Luego: CAD STEP real + export a NX
Pasar del ejemplo inventado a piezas reales de la empresa y preparar el resultado para CAM.

---

## Analogía rápida

Es como encajar una foto borrosa y rota de una silla sobre el plano de la silla nueva:

- Los **tornillos del asiento** (agujeros) te dicen cómo orientar.
- El **asiento gastado** no debes forzar a coincidir con el dibujo, o tuerces todo.
- Al final quieres saber **cuánto metal te queda** para cortar otra pieza dentro.
