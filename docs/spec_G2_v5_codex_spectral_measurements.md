# Especificación G2 v5 · `g2_measure_lines` — pesos, escala sin sesgo, velocidad del ajuste y flujo adoptado

Fecha: 2026-11-20. Enmienda a `docs/spec_G2_v4_codex_spectral_measurements.md`, que sigue vigente en todo lo demás
(continuo de plantilla, nula espectral, escala aplicada = max de las dos y 1, límite al 99 %, V3). Decisiones del
autor del 2026-11-20 sobre la auditoría del 2026-11-18 (`~/muse_sesion_20261118/auditoria/RESULTADOS.md`, T1, T5 y
puntos 6–7 de T11): «En 4 sigo tu recomendación» (estimador único del flujo) y «5 con los pesos».

## 1 · Pesos: `flux_err_stat`

`_load_spectrum` pesa con `flux_err_stat` si el producto la tiene (si no, `flux_err`), por la misma razón que E1 y E3
(spec E3 v3 §1): `flux_err = flux_err_total` lleva el 9.4 % de la PSF sobre la propia línea, y el ajuste gaussiano,
que pasa a ser el flujo adoptado (§4), pesaba el núcleo de la línea con su propio flujo. QC:
`input_spectrum.error_column`.

## 2 · La escala empírica, sin el sesgo del máximo de 33

`empirical_scale` (v2 §3; v4 §2 para la nula espectral) tomaba `sigma_inflation` = cuantil 99 de los z de la nula /
2.326. Con 33 controles el cuantil 99 es su máximo, que con 33 gaussianas vale en media 2.07: la inflación salía
**0.89 ± 0.21 cuando es 1**, y los límites de G2 quedaban ~10 % apretados.

Ahora `sigma_inflation` = la raíz del valor cuadrático medio de los z, **alrededor de cero** (no de la media, para que
un sesgo común de la nula cuente como ruido); `inflation_estimator = "rms_about_zero"`. El cuantil se sigue
publicando como diagnóstico (`z_quantile`, con el estimador de E3). La misma función da las dos escalas, así que
cambian **las dos**, la espacial y la espectral. Y `fap_empirical` = (k + 1)/(n + 1), como `empirical_fap` de E1:
con k = 0 no es 0.

Efecto medido (2026-11-20, sin escribir, `compute_stage_g2` sobre los productos de D2 de los runs del paper, las dos
escalas con el código nuevo): **ninguna línea cambia de estado ni de etiqueta** en ninguno de los dos objetos. Hα:

| | espectral (rms / q99) | espacial (rms / q99) | z_emp (rms / q99) | estado |
|---|---|---|---|---|
| ROXs 42B b | 1.01 / 0.80 | 1.13 / 0.93 | 3.12 / 3.52 | `marginal` |
| ROXs 12 b | 1.28 / 0.99 | 1.43 / 1.16 | 14.27 / 17.64 | `detected` |

En Hβ la espectral baja un poco en 42B b (1.23 frente a 1.33) y sube en 12 b (1.32 frente a 1.20). Una nula con cola
más pesada que la gaussiana tendría su cuantil por encima de la RMS: la escala aplicada sigue siendo la mayor de las
dos nulas (v4 §3), y el cuantil queda en el QC para verlo.

## 3 · Centro y velocidad del ajuste

`measure_line` publicaba como `centroid_A` / `rv_kms` el **primer momento** sobre la ventana, que las alas ruidosas
arrastran (el «−24 ± 10 km/s» de tab:accretion para 12 b; el centro ajustado da −12.3 ± 9.9 respecto a la
sistémica). Ahora, si el ajuste de perfil (gaussiana de anchura libre convolucionada con la LSF, `_fit_profile`)
converge, `centroid_A`, `centroid_err_A`, `rv_kms` y `rv_err_kms` son los del ajuste (`rv_err_kms` suma en
cuadratura el error de calibración en λ) y `rv_source = "profile_fit"`; si no, el primer momento y
`rv_source = "first_moment"`. El primer momento queda siempre en `centroid_moment_A`, `centroid_moment_err_A`,
`rv_moment_kms` y `rv_moment_err_kms`.

## 4 · El flujo adoptado de una detección: el ajuste gaussiano

Hasta ahora G3 tomaba, para una línea detectada, la integración directa (`flux_direct`), que depende de las ventanas
del continuo (27 % entre las dos estimaciones de la nota (e) de tab:accretion); el filtro de E1 a 1× LSF pierde ~16 %
en una línea algo resuelta. El estimador único es el **ajuste gaussiano de anchura libre ⊗ LSF** (`flux_fit`):

- G2 publica su error **medido**: `flux_fit_sigma_emp`, la SD (ddof = 1) del mismo ajuste en los controles con el
  centro y la anchura del objeto fijos, el mismo continuo (recta o plantilla × polinomio) y el mismo peso
  (`lines.flux_fit_sigma_from_controls`). `flux_fit_err` sigue siendo solo el de la amplitud del ajuste.
- G3 (`stage_g3_accretion`): una línea detectada usa `flux_fit`; sin él (una tabla anterior, o el ajuste no
  convergió), `flux_direct`, y `halpha_flux_source` lo dice («G2 direct integration (no profile fit)»). Los límites no
  cambian (E3 para Hα, el 5σ de G2 para las demás). Esto enmienda la v4 §5 («G3 no se mueve»).
- Para comparar los métodos a un mismo ancho, E1 publica además el máximo del barrido solo a 1× LSF (`flux_lsf1`,
  `sigma_lsf1`, `z_lsf1`, `peak_wave_lsf1_A`): `matched_flux` es el de la plantilla de z máxima, y mezclar anchos
  (cuatro métodos a 1×, dos a 2×) inventaba el 12.1 % de dispersión entre métodos (2–5 % a un ancho). La detección de
  E1 no cambia.
- `scripts/paper_tables.py`: tab:accretion con `flux_fit ± flux_fit_sigma_emp`; tab:lines y la dispersión entre
  métodos con `flux_lsf1` (con las columnas viejas si la tabla es anterior).

## 5 · Verificaciones

Tests nuevos: `test_filtro_pesa_con_error_estadistico.py` (§1), `test_g2_escala_sin_sesgo.py` (§2),
`test_lines_rv_del_ajuste.py` (§3), `test_flujo_linea_estimador_unico.py` (§4). **Dos tests existentes fijaban la
escala vieja** y se cambiaron con el «sí» del autor del 2026-11-20 (`tests/test_g2_empirical_scale.py`):
`test_a_genuinely_strong_line_survives_the_empirical_scale` (`fap_empirical == 0.0` → 1/201) y
`test_the_quantile_is_the_same_estimator_E3_uses` (inflación = cuantil / 2.326 → la RMS alrededor de cero; la igualdad
del cuantil con E3 se conserva).
