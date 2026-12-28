# Spec E4r — el rendimiento de Hα con la fuente de R

**Estado:** implementado el 2026-12-19 (cambio 5 de la re-corrida final,
`~/muse_sesion_20261218/plan_recorrida/PLAN.md` § 3 fila 5). Módulo
`musepipe/stages/stage_h04r_response_injection.py`; test `tests/test_h04r_rendimiento_fuente_r.py`.

## 1 · Por qué

C2 por exposición con la respuesta (cambios 1–3) divide el compañero por R(λ), medida poniendo en las posiciones de
control la primaria de cada exposición ⊗ su borrón con el brillo del compañero. Si además los límites se dividieran por
el rendimiento de E4 (la línea hecha con el modelo de PSF en el cubo combinado), una parte se corregiría dos veces.
**Decisión 2 del autor (opción A, 18-12):** una E4 que inyecte la línea con la misma fuente que R, extraiga, combine y
divida por R; mide lo que queda (el filtro de E1, el continuo local, el anillo con la luz de la línea) y se espera ≈ 1.
El prototipo (`~/muse_noche_20261218_e4_nueva/`, regla 688ea367…) dio T(5) = 0.9978 (ROXs 12 b) y 0.9964
(ROXs 42B b): lectura T1.

## 2 · Procedimiento

1. Comprueba que C2 corrió por exposición con R (QC de C2 y `spec_aperture_response.npz`) y rehace su preparación
   (`prepare_response`, las mismas exposiciones y el mismo borrón).
2. Ventana `h04r_window_A` (por defecto 6290–6840 Å, 440 canales). Centro de la línea: el pico de Aperture de E1
   (`peak_wave_lsf1_A`), en el eje de D2; se inyecta en el λ del cubo que D2 lleva a ese centro (D2 corrige el eje).
3. Por exposición: la fuente de R (con y sin borrón) y, por factor de plantilla (`h04r_template_width_factors`, por
   defecto 1 y 2), una línea gaussiana de FWHM = LSF × factor a los niveles z × SD del filtro sobre los controles de C2
   (`h04r_snr_grid`, por defecto 3, 5, 10, 20), en las posiciones de control con la fase de píxel del compañero.
   Aperture de C2 (caja de 3 px, anillo, `apcorr` del radio de normalización de esa exposición) con y sin la línea.
4. Combinación con los pesos de C2, ÷ R de C2. Filtro de E1 (rama del objeto: continuo de mediana corrida de 80 Å con
   la máscara sin líneas; error `flux_err_stat` y canales buenos de D2). Recuperado = filtro(con) − filtro(sin) en cada
   posición; **T = mediana de recuperado / inyectado**; error estadístico = SD entre posiciones / √n; S/N = flujo / SD
   del filtro sin línea entre posiciones.
5. **q = R sin borrón / R con borrón − 1** (medianas en 6547.8–6577.8 Å). **Error que lee E3: T ⊕ q** (decisión del
   autor, 19-12), sin el término de la PSF ±10 % de E4.

Es diferencial (con − sin línea sobre los mismos datos): el ruido se cancela y T es la parte sistemática. **No da
completitud**; para la fracción de detecciones a cada S/N hay que inyectar sobre el ruido, como E4.

## 3 · Productos

| producto | contenido |
|---|---|
| `tables/injection_throughput_response.csv` | por factor y nivel: `snr`, `throughput`, `throughput_err` (T ⊕ q), `throughput_stat_err`, `blur_q`, … (columnas que E3 lee) |
| `stages/stage_h04r_injections.npz` | T por posición, R de la ventana con y sin borrón, R de C2, exposiciones y pesos |
| `stages/stage_h04r_qc.json` | `status`, entradas con sha, línea, `by_template_factor`, `blur`, `throughput.per_method_at_snr5` (G2), `checks` |

## 4 · Comprobaciones (`status = pass` solo si pasan las tres)

- **V1** — la R con borrón de esta etapa en la ventana es la R (sin rellenar) de C2 a ≤ 1e-6.
- **V2** — los núcleos del borrón son los de C2, exactos.
- **V3** — todas las exposiciones de C2, el mismo número de posiciones en todas y todo finito en la ventana.

## 5 · Quién lo lee

E3 y G2, **solo** para los métodos de `h04r_apply_to_methods` (hoy solo `aperture`). Sin E4r, o con `status` distinto
de `pass`, E3 y G2 paran: nunca vuelven a E4 en silencio. E3 declara de dónde sale cada throughput
(`throughput_by_method_from`). Sin el knob, todo como antes.

## 6 · Diferencia declarada con el prototipo

El prototipo inyectó la línea en el centro de E1 sobre el eje λ del cubo y filtró en ese centro sobre el eje de D2,
que D2 corrige. Aquí la línea va donde D2 la centra. Con los centros del prototipo, las funciones lo reproducen (test
real: T(z) a 12 decimales, las inyecciones por exposición a ≤ 1e-6).

**Medido el 2026-12-19** con las funciones de aquí sobre los runs del paper (todas las exposiciones, pesos y R del
prototipo; solo lectura; `~/muse_sesion_20261218/plan_recorrida/cambio5_centro/`): la línea centrada cae 0.069 Å (ROXs 12 b) y 0.096 Å (ROXs 42B b) más arriba en el eje del
cubo, y con ella **T(5) = 1.0000 en los dos objetos** (z de 3 a 20: 0.9997–1.0001 y 0.9999–1.0003), frente a 0.9978 y
0.9964 del prototipo: el déficit del prototipo era el desfase del centro. q = 4.5 % y 2.0 %, los del ensayo. El
throughput de Aperture que leería E3 es así 1.000 ± 0.045 (ROXs 12 b) y 1.000 ± 0.020 (ROXs 42B b), frente a
0.987 ± 0.086 y 0.978 ± 0.085 de la E4 del cubo.
