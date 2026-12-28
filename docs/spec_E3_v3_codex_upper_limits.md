# Especificación E3 v3 · `H03_upper_limits` — los pesos, la σ y el error del throughput

Fecha: 2026-11-20. Revisión de `docs/spec_E3_v2_codex_upper_limits.md` (que sustituye a la v1 en la definición del
límite), vigente en todo lo demás: la fórmula `(max(F, 0) + z_CL · σ) / throughput`, el nivel del 99 %, la cola
compartida con E1, `product_kind` y el knob `h03_limit_definition` no cambian. Cambian **qué error pesa el filtro**,
**qué σ entra en la fórmula** y **el término de PSF del error del throughput**. Decisiones del autor del 2026-11-20
sobre la auditoría del 2026-11-18 (`~/muse_sesion_20261118/auditoria/RESULTADOS.md`, T5 y punto 9): «5 con los
pesos» y «2 sí el máximo».

## 1 · El filtro pesa con `flux_err_stat`

D2 escribe `flux_err = flux_err_total`, que lleva el término multiplicativo de la PSF (`sys_psf`, 9.4 % del flujo)
**también sobre la propia línea**: en el pico de Hα de ROXs 12 b el error pasa de 46 a 89, el filtro pesa el núcleo
~4 veces menos que las alas y su σ formal se infla (la z impresa de 12 b, 11.5, es 13.4–13.9 con la σ de los
controles). El término de PSF es un error de escala común a todos los canales, no ruido de canal: no debe pesar.

Un solo helper, `stage_h01_detect.matched_filter_error(product)`, devuelve la columna `flux_err_stat` si el producto
la tiene y `flux_err` si no, **y dice cuál** (`MATCHED_FILTER_ERROR_COLUMN`). Lo usan E1 (`analyze_halpha_method`,
`_good_detection_mask`), E2, E3 (`_measured_flux_from_product`, `_matched_sigma_from_product`; el payload lleva
`error_column`) y G2. E1 lo declara en su QC (`templates.error_column_by_method`); el resto de la spec E1 v2 no
cambia. E4/E4b no cambian: sus productos en memoria no tienen columnas de D2.

## 2 · σ = max(formal, controles)

La v2 §1 dice que σ es «la dispersión del estadístico del filtro adaptado en los controles, la misma que usa E1».
El código usaba la σ **formal** del filtro (del vector de error). Medido en ROXs 42B b (SD de los controles / σ
formal): aperture 0.98, optimal LS 0.66, optimal PSF-sub 0.82, psffit 1.01, SGF 1.27, LPM 1.39.

`SIGMA_RULE = "max(formal, controls)"`, en `matched_sigma_for_method_factor`:

- `sigma_controls`: la SD (ddof = 1) de `matched_filter_point` en los 33 controles calibrados de D2, con los
  residuos de E1 (`_control_residuals`, ventana `h01_continuum_window_A`), en el mismo centro y ancho de plantilla
  que el objeto y con los mismos pesos (§1).
- σ = la mayor de las dos. La menor no se usa: con la formal por debajo de la SD el límite quedaba corto (SGF, LPM);
  con la SD por debajo de la formal (optimal LS, PSF-sub), la formal es el error propagado de este espectro, y
  bajarlo con 33 controles de media positiva no es conservador.
- Sin controles en disco, o si no se pueden medir: σ formal, `sigma_issue` en `open_issues` (no en silencio).
- El knob `h03_matched_sigma_by_method` sigue mandando sobre todo esto; el respaldo desde la tabla de E1 no lo aplica.
- Tabla: columnas nuevas `sigma_formal`, `sigma_controls`, `n_controls_sigma` (con la misma escala de unidades de
  flujo que `matched_sigma`); el payload lleva `sigma_rule` y, si mandan los controles, `sigma_source`.

Efecto en ROXs 42B b (10⁻¹⁸, con la cadena de antes): límites 6.37 / 7.47 / 5.38 / **5.31** / 5.14 / 5.27 contra
6.37 / 7.47 / 5.38 / **5.30** / 4.50 / 4.40 impresos; el canónico (psffit) no se mueve. Dispersión entre métodos
22.0 % → 17.3 %.

### 2.1 · El umbral de detección va con la σ formal (enmienda del 2026-11-22)

El máximo vale para el límite `(max(F, 0) + z_CL · σ)`: z_CL = 2.326 es el cuantil gaussiano y no sabe nada de los
controles. El **umbral** no: `z_umbral` (y `z_5sigma_extrap`) salen de la cola de los máximos de los controles, que
E1 barre con el vector de error del **objeto** (`matched_filter_error`), así que están en unidades de la σ formal y
ya llevan el exceso de dispersión de los controles. `z_umbral · max(formal, controles)` lo contaba dos veces: en el
psffit de ROXs 12 b (una detección, donde el umbral es lo que E3 publica como sensibilidad) el umbral pasaba de
3.75 a 5.15 × 10⁻¹⁸, ×1.37 = σ_controles / σ_formal (lectura de la re-corrida, `~/muse_sesion_20261122/lectura/LECTURA.md`
§5.1; el defecto era del código de esta v3).

- `limit_conversion_chain(..., threshold_sigma=...)`: `f_stat_threshold_99 = z_umbral · threshold_sigma` y
  `f_stat_5sigma_extrap = z_5σ · threshold_sigma`; sin `threshold_sigma`, la σ del límite (lo de antes).
- `threshold_sigma_from_payload`: la `sigma_formal` que guarda `SIGMA_RULE`; sin ella (knob, respaldo desde la tabla
  de E1), la σ del límite, que ya es la del umbral.
- Tabla y QC: columna nueva `threshold_sigma`; `limit_definition.threshold_sigma` lo dice y la fórmula del umbral
  pasa a `z_threshold * sigma_formal`.
- El S/N al que se interpola el throughput no cambia (`z_umbral` en el umbral; `(max(F, 0) + z_CL σ) / σ` en el
  límite).

Efecto (runs re-corridos del 2026-11-21): el límite citable de ROXs 42B b (`measured_plus_margin`) no se mueve; sus
umbrales, 3.49–4.86 × 10⁻¹⁸ (dispersión 10.5 %). ROXs 12 b: umbrales 3.75–4.40 × 10⁻¹⁸ (5.8 %), contra
5.1 × 10⁻¹⁸ en psffit y 8.5 % con el defecto. Ningún veredicto cambia.

## 3 · El error del throughput: el término de PSF de su método, sin contar dos veces

- **E4** publica, además del escalar de hoy (`throughput.psf_perturbation_pct`, la mediana de los seis), un
  `psf_perturbation_pct_by_method`: el término de PSF ±10 % de cada método, o `None` si E4 no lo midió para ese
  método (antes era un 0.0 silencioso).
- **E3** (`_psf_perturbation_frac(h04_qc, method)`) toma el de su método (`per_method`); si E4 dice `None`,
  `unmeasured_for_method` y un `open_issue`; con un QC de E4 anterior a la clave, el escalar (`pooled_all_methods`);
  sin nada, `absent_in_h04_qc` y otro `open_issue`. La fuente viaja en `throughput_source` (`"...; psf term
  <fuente>"`) y en `psf_term`. Para 12 b el término de psffit es ±0.07, no el ±0.09 de la mediana.
- `_throughput_records` cuenta solo las filas de su método y de la variante `nominal` (sin columna `variant`, todas
  son nominales): las filas de PSF ±10 % de E4 entraban en la interpolación del throughput y contaban dos veces la
  incertidumbre que el término de PSF ya lleva.

## 4 · Verificaciones

Tests nuevos: `test_filtro_pesa_con_error_estadistico.py` (§1), `test_h03_sigma_max_controles.py` (§2),
`test_h03_umbral_sigma_formal.py` (§2.1),
`test_throughput_psf_por_metodo.py` (§3), `test_h03_paths_seis_metodos.py` (los productos de sgf y lpm en
`stage_h03_paths`, que faltaban). Los tests de la v1/v2 (`test_h03_chain.py`, `test_h03_matched_sigma_source.py`,
`test_h03_tail.py`, `test_injection_regression.py`, `test_h04_injection_psf.py`) pasan sin cambios.
