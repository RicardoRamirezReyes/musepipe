# Spec C1p — la posición del compañero con la PSF de MUSE

Cambio 7 de la re-corrida final (plan `~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3, fila 7; lista de la
re-corrida, punto 1, 25-11-2026). Autor, 20-12-2026: «sí, escribe el cambio 7».

## 1. Por qué

B3 (`stage01c_localize`) sitúa al compañero con una gaussiana circular + constante en un sello de 9×9 px, sobre la
banda del compañero (8800–9350 Å en los dos objetos) menos la mediana azimutal del halo de la primaria. Lo hace así
porque corre antes de C1, y C1 necesita esa posición para enmascarar al compañero. El compañero no es una gaussiana:
es la PSF de MUSE (más su borrón). El prototipo del 25-11 (`~/muse_sesion_20261125/posicion_psf/sonda_posicion.py`)
midió, en los runs del paper, que la PSF de C1 lo mueve 0.017 px (ROXs 42B b) y 0.022 px (ROXs 12 b), y que eso
cambia el flujo ≤ 0.02 % (PSF fitting) y ≤ 0.008 % (caja 3×3). Es un ajuste chico que arrastra la cadena sin mover el
resultado: va a la re-corrida final.

## 2. Qué hace

1. **La imagen de B3, rehecha con sus funciones**: el cubo de B2 (`_select_input_cube_path`, mediana de la pila), la
   primaria (`measure_primary`), la FWHM de B3 (`stage01c_psf_fwhm_px` o `estimate_fwhm_px` en la banda roja), la banda
   de `companion.band_used_A`, la máscara de la primaria y `subtract_azimuthal_median`. **Ancla:**
   `detect_restricted_source` sobre esa imagen tiene que devolver `companion.pos_yx` del QC de B3 a ≤ 1e-6 px; si no,
   el QC de B3 no es de este cubo o de este código, y la etapa para.
2. **La plantilla**: la PSF de C1 (`psf_model.json`, la de UNA fuente puntual, también en la binaria de 42B b)
   evaluada con `psf.evaluate_psf_model` cada 50 Å en la banda (centros desde el borde + 25 Å), normalizada a suma 1 en
   cada λ y promediada; rejilla de ±15 px con paso 0.05 px, por px²; se interpola con splines cúbicos
   (`map_coordinates`, `order=3`).
3. **El ajuste**: fondo + amplitud × plantilla(y − y0, x − x0) por mínimos cuadrados (`least_squares`, ≤ 2000
   evaluaciones) en el sello de B3 (semilado `stage01c_centroid_stamp_half_size` = 4, centrado en la posición de B3
   redondeada), partiendo de la posición de B3. **Solo cambia el perfil**: sello, fondo y punto de partida son los de B3
   (la variante P4 del prototipo; P8, P4p y P8p quedan en los knobs `c1p_stamp_half_size_px` y `c1p_background`).
   Errores: de la jacobiana, escalada con la varianza del residuo; `err_px` = rms de ey y ex.
4. **Límites**: el ajuste tiene que converger con errores finitos, y quedar a ≤ `c1p_max_shift_px` (0.5 px) de B3.

## 3. Qué escribe

`stages/stage_c1p_psf_position_qc.json`: una **copia** de `stage01c_qc.json` (todas sus claves, para que cualquier
lector del QC de B3 lo pueda leer igual) con `companion.pos_yx`, `pos_xy` y `err_px` del ajuste, la de B3 en
`companion.pos_yx_b3`/`err_px_b3`, `stage = "C1p_psf_position"`, `status = "pass"` y el bloque `position_refinement`
(entradas con sha256, la imagen y el ancla, la plantilla, el ajuste, `delta_vs_b3`, `flux_effect_pct` y lo que no se
actualiza). No se recalculan la astrometría (separación y PA), los centroides cromáticos, la fuente de campo ni la
primaria: son de B3 (0.02 px × 25 mas < 1 mas).

## 4. Quién la lee

`musepipe/positions.py`, knob `companion_position_from`:
- sin la clave o `"b3"`: todas las etapas leen `stage01c_qc.json`, como siempre (al bit);
- `"psf"`: C1b, C2 (cubo y por exposición), C3, C4, C5, C6, C7, E1b, E2 (T2), E4 (su rejilla y sus extractores),
  E4b y E4r leen el documento de C1p; si falta, paran (nunca la de B3 en silencio). Con `"psf"` y además
  `x01_positions_qc` o `x03_positions_qc`, paran por ambiguo.
- **C1 sigue con B3** siempre (C1p depende de C1). Tampoco cambian E3 (separación), G4 (astrometría y S/N de B3) ni el
  diagnóstico de halo de D2 (`unsubtracted_aperture_reference`, que solo recibe la carpeta).

## 5. Tests

`tests/test_c1p_posicion_psf.py`: sintéticos (la plantilla suma 1; una fuente con la PSF en una posición subpíxel
conocida se recupera; el documento es la copia de B3 con el compañero cambiado; el ancla y los límites paran; el
resolvedor y cada lector con y sin el knob) y reales (`external_data`, `slow`): en los dos runs del paper reproduce la
variante P4 del prototipo (`posicion.json`) al bit, sin escribir nada.

## 6. Orden en la re-corrida

C1 → **C1p** → C1b → 04b → C2 … En los runs finales (`ROXs1*_final_20261219`) C1b ya corrió con la posición de B3:
con `companion_position_from = "psf"` hay que correrlo otra vez después de C1p (04b no lee la posición de B3: toma la
suya del QC de stage04). C1p entra en el orden de `rerun_chain.py` con el cambio 12.
