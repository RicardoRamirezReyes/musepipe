# Modelo de ruido canónico (MUSE ROXs 12)

> Nota canónica del modelo de ruido para la cadena MUSE. Consolida en un solo lugar el
> conocimiento hoy repartido en varios QC, para que **toda etapa futura lo cite en lugar
> de re-derivarlo**. Cada cifra lleva al lado la ruta del QC/notebook de la que se tomó
> (verificadas en disco el 2026-07-10).
>
> **Las cifras de §1–§3 son del cubo ADP de julio (`ROXs12b_B_adp`).** Las de los dos runs
> del paper están en la tabla de abajo (leídas del QC el 2026-10-26, con C4 v2
> `decoupled_c0`). La regla no cambia; los factores sí, y son mayores.

| | `ROXs12b_B_adp` (julio) | `ROXs12b_invvar` | `ROXs42Bb_realigned` |
|---|---|---|---|
| A4/M5: STAT por spaxel (mediana) | 4.26× | 7.01× | 8.18× |
| A4/M5: STAT en caja 3×3 (mediana) | — | 12.64× | 17.17× |
| G1: longitud de correlación espectral | 1.45 ± 0.08 can. | 1.37 ± 0.01 can. | 1.49 ± 0.04 can. |
| G1: n_eff / n | 0.69 | 0.73 | 0.67 |

Fuentes: `runs/<RUN>/stages/stage00q_qc.json` → `m5_stat` (`factor_spaxel_median`,
`factor_box3_median`) y `runs/<RUN>/stages/stage_g1_qc.json` → `covariance`.

**La correlación espectral depende de la extracción, no solo del cubo** (2026-10-26). G1 la
mide sobre los controles de psffit. Con el plano compartido de C4 v1, en 42B b daba
2.60 ± 0.16 canales y n_eff/n = 0.38 (copia `runs/ROXs42Bb_realigned/stages/_antes_c4_c0_*`).
El pedestal de banda ancha de ese plano, distinto en cada control, correlacionaba los canales.
Con C4 v2 (`decoupled_c0`) baja a 1.49 ± 0.04 y n_eff/n = 0.67, como en 12 b (antes 1.39 y
0.72). La inflación espacial no cambia: es del cubo.

---

## Resumen operativo (la regla que importa)

**Ninguna etapa usa la extensión `STAT` del cubo directamente para σ, ni asume √N entre
píxeles vecinos.** El STAT subestima el ruido y el remuestreo introduce correlación
espacial/espectral. Por tanto **σ SIEMPRE se estima de forma empírica**, a partir de
controles procesados exactamente como el objeto (principio *"control = objeto"* de D1 v2,
ver `docs/spec_D1_v2_codex_method_comparison.md`).

---

## 1. El STAT subestima el ruido de apertura (A4 / M5)

- **Factor de subestimación por spaxel (mediana): 4.26×** en el cubo ADP — el STAT subestima
  el ruido de apertura ~4× (`stage_status = red`). En los runs del paper es 7.0× y 8.2×
  (tabla de arriba).
  Fuente: `runs/<RUN>/stages/stage00q_qc.json` → `m5_stat.factor_spaxel_median`
  (idéntico en `ROXs12b_B_adp` y `ROXs12b_realigned`; nota del QC:
  *"STAT underestimates aperture noise ~4x (blocker #7); D2 uses empirical noise."*).
- Causa: la covarianza introducida por el remuestreo del cubo (ver §3–§4). El STAT propaga
  varianza por píxel independiente, hipótesis rota tras el regrid.

## 2. Inflación de ruido espacial integrada en apertura

La varianza de la suma en una caja N×N respecto a la suma de las varianzas por píxel, medida
sobre **diferencias de canales adyacentes** (6600–6800 Å) del cubo alineado, que quitan todo lo
estático (auditoría 2026-11-18, `~/muse_sesion_20261118/auditoria/T11_codigo/`):

| Caja | `ROXs42Bb_sinbanda_20261111` | `ROXs12b_sin270_20261115` |
|---|---|---|
| 2×2 | 1.57 | 1.51 |
| **3×3** | **1.68** | **1.67** |
| 4×4 | 1.72 | 1.69 |
| **5×5** | **1.83** | **1.79** |

Coincide con el cociente por canal de A4/M5 (STAT en caja 3×3 / STAT por spaxel: 1.8 y 1.9).

**Un `covariance.spatial_inflation_by_box` de G1 sin `spatial_inflation_method` no vale** (5.5× en
3×3, 19× en 5×5; 6.45/16.96 en el cubo de julio): hasta la auditoría, `scripts/run_g1.py` lo calculaba
sobre una mediana de continuo de 160 canales en una esquina sin restar, y medía la estructura suave del
halo (quitar un plano deja 5.5/17; una mediana 9×9, 1.2–1.6/1.8–2.8), no el ruido. Ningún código lo usa
aguas abajo. Desde la rama `recorrida-auditoria` G1 lo mide sobre diferencias de canales adyacentes
(`covariance.spatial_inflation_from_channel_differences`; el QC lleva `spatial_inflation_method`,
percentiles 16–84 y número de pares) y da las cifras de la tabla; los QC de G1 lo tendrán tras la re-corrida.

Cualquier σ de apertura calculado como √(Σ STAT) está mal: por el factor de §1 y por éste.

## 3. Correlación espectral (G1)

Fuente: `runs/ROXs12b_B_adp/stages/stage_g1_qc.json` → `covariance`
(`spectral_file = stages/g1_channel_covariance.npz`):

- **Longitud de correlación: 1.45 ± 0.08 canales** (`corr_length_channels_median = 1.4508`,
  `corr_length_bootstrap_err = 0.0833`).
- **Canales efectivos: n_eff / n = 0.69** (`n_eff_over_n_median = 0.6918`). Solo el ~69 %
  de los canales cuentan como independientes: promediar en λ NO gana √N.

## 4. Origen físico cuantificado: el shift subpixel de stage01 (notebook 01b, T4)

El shift subpixel (spline orden 3) de la alineación de stage01 **reduce la varianza del
ruido blanco e introduce autocorrelación vecino-a-vecino** — la fuente física de §1–§2.
Fuente: `01b_align_resampling_tests.ipynb`, test **T4** (productos:
`tables/stage01b_noise_corruption.csv`, QC de stage01b):

| Shift (px) | Varianza residual | Autocorr. vecino | σ subestimado |
|---|---|---|---|
| 0.25 | 0.763 | +0.136 | +12.7 % |
| 0.50 | 0.581 | +0.264 | +23.8 % |

(El peor caso T4 registrado: var 0.581, autocorr +0.264 @ shift 0.50.) T6 confirma que el
modo `subpixel` baja la varianza a 0.570 e introduce autocorr +0.248 frente al ruido blanco
(`var≈1.0`) de los modos `none`/`integer`. Esto explica por qué el STAT (que asume ruido
blanco por píxel) subestima: tras el remuestreo el ruido está correlacionado.

## 5. Regla operativa (consecuencia)

1. **Nunca** usar `STAT` directamente como σ ni asumir √N entre píxeles/canales vecinos.
2. Estimar σ **empíricamente** de controles procesados idénticamente al objeto, al **mismo
   radio** y con la **misma cadena** de extracción/calibración (principio *control = objeto*
   de D1 v2). Así el σ hereda automáticamente la inflación de §2, la correlación de §3 y la parte
   compartida entre exposiciones del mismo ángulo y la misma noche de §6.
3. Reportar FAP/significancia con esa σ empírica (p. ej. E1 con ≥ 31 controles).

---

## 6. Correlación vóxel a vóxel en λ, espacio y tiempo (2026-12-02)

Hasta aquí la correlación se medía integrada: la inflación de una caja (§2) y la n_eff/n de los
espectros extraídos (§3). El 2026-12-02 se midió la de un vóxel con otro, en las 59 exposiciones
alineadas (runs `*_sincomb_20261109`) y en los dos cubos combinados del paper
(`stages/stage02_xcorr_cube_stack.fits`), en 5300–5500, 6600–6800 y 8400–8600 Å. Método: a cada
spáxel se le resta una cuadrática en λ; cada canal se divide por su dispersión robusta; |z| > 6 se
descarta; dos regiones, el anillo a la distancia del compañero (±8 px) y el campo lejano. El mismo
cálculo sobre ruido blanco da el sesgo del método (−0.019 en λ por la cuadrática; < 0.004 en el
espacio), que se resta. Scripts y lectura fuera del repo:
`~/muse_sesion_20261202/ruido_correlacion/` (`correlacion.py`, `lee.py` → `lectura.txt`).

| Correlación de un vóxel con… | ROXs 42B b | ROXs 12 b |
|---|---|---|
| el canal vecino (1.25 Å) | +0.17…+0.18 | +0.18 |
| 2–8 canales más allá | −0.01…0.00 | −0.01…0.00 |
| → n_eff/n de un espectro de vóxel | 0.78–0.80 | 0.78–0.79 |
| el spáxel vecino (x / y) | +0.24…+0.29 / +0.27 | +0.23…+0.26 / +0.20…+0.21 |
| el spáxel diagonal | +0.05…+0.07 | +0.04…+0.05 |
| un spáxel a 2 px | −0.04…−0.05 | −0.02…−0.03 |
| → inflación de la caja 3×3 / 5×5 | 1.69–1.79 / 1.83–2.02 | 1.59–1.66 / 1.71–1.83 |
| el spáxel vecino en el canal vecino (producto) | +0.042 (+0.046) | +0.035 (+0.038) |
| otra exposición, mismo ángulo y misma noche | +0.03…+0.04 | +0.05 |
| otra exposición, otro ángulo u otra noche | 0.000–0.002 | 0.000–0.0003 |

(Medianas de las exposiciones; los rangos cubren las tres ventanas y las dos regiones. Entre exposiciones:
vóxel a vóxel sobre el mismo cielo en 6600–6800 Å; al azar, los mismos pares desfasados 20 canales,
±0.001.)

- **λ: solo el canal vecino.** Igual en las tres ventanas, los dos objetos, las dos regiones y el cubo
  combinado. Por vóxel n_eff/n ≈ 0.79; los espectros extraídos dan 0.67–0.73 (§3): la extracción añade.
  Excepción: el anillo de 42B b en el rojo de su cubo combinado (+0.22, y +0.035 a dos canales),
  probablemente residuos del halo y del propio compañero.
- **Espacio: los vecinos, con un lóbulo negativo a 2 px**, la huella de la interpolación por spline del
  alineado (§4). La inflación de caja que se deduce de estas correlaciones coincide con la medida en
  diferencias de canales (§2): validación cruzada. Igual en las tres ventanas: es del remuestreo, no de
  la PSF.
- **Separable** en espacio × λ (el vecino espacial en el canal vecino ≈ el producto).
- **Anisotropía instrumental:** la dirección de mayor correlación gira con el ángulo del rotador. La
  componente diagonal vale −0.06 a 45° y 225°, +0.06 a 135° y 315°, y 0 a múltiplos de 90°, igual en
  los dos objetos; en la dirección favorecida el vecino llega a ~0.33 y a ~0.18 en la otra.
- **Tiempo:** el ruido de exposiciones con distinto ángulo o de noches distintas es independiente. Con el
  mismo ángulo y la misma noche comparten +0.03…+0.05 (hasta +0.09 entre exposiciones seguidas), también
  lejos de la primaria: una parte atada al instrumento que dura una noche (¿residuos del cielo o del flat
  por rebanada? sin identificar). Con 2–3 exposiciones por ángulo y noche sube la varianza de la
  combinación un 3–8 %.

**Consecuencia:** ninguna regla cambia (§5). El σ de controles hereda las tres correlaciones; el STAT no.
Promediar canales gana √(0.79 N) y no √N por vóxel (menos tras una extracción), y combinar exposiciones
de la misma noche y el mismo ángulo gana algo menos que √N.

---

### Referencias de QC (rutas)

- M5: `runs/<RUN>/stages/stage00q_qc.json` → `m5_stat`
- G1 (inflación espacial + correlación espectral): `runs/ROXs12b_B_adp/stages/stage_g1_qc.json` → `covariance`
- Origen físico (shift subpixel): `01b_align_resampling_tests.ipynb` (T4)
- Principio control = objeto: `docs/spec_D1_v2_codex_method_comparison.md`
- Correlación vóxel a vóxel (§6): `~/muse_sesion_20261202/ruido_correlacion/lectura.txt` (fuera del repo)
