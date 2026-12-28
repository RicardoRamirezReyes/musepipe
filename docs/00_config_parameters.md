# Guia de parametros de `00_config`

Esta guia documenta los parametros definidos por `legacy/00_config.ipynb` (el
notebook que los escribia; ver la seccion `legacy/` del README: no se versiona)
y guardados en
[`runs/LkCa_15/config/config.json`](../runs/LkCa_15/config/config.json).

> Sigue siendo referencia **viva**: 76 de los parametros documentados aqui los
> lee hoy `musepipe/` + `scripts/`. Lo obsoleto es el notebook que los generaba,
> no las claves: hoy se editan en `runs/<RUN_ID>/config/config.json`.

El objetivo de `00_config` es actuar como la fuente unica de verdad para el
resto del pipeline: rutas, lista de cubos, decisiones cientificas, geometria de
diagnostico y opciones de procesamiento. Los notebooks posteriores deberian leer
`config.json` en vez de repetir valores a mano.

Fecha de la documentacion: 2026-06-14.

> Nota: este archivo Markdown es una instantanea estatica. Cuando sea necesario
> mostrar valores vivos del run, los notebooks deben leer `config.json` y
> generar Markdown con `display(Markdown(...))`. Si `config.json` no esta
> disponible, la documentacion debe seguir funcionando como guia descriptiva.

## Como Usar Esta Guia

- `Valor actual` describe el run activo `LkCa_15`.
- `Cuando cambiarlo` indica la situacion tipica en que conviene modificar ese
  parametro.
- Las coordenadas espaciales internas del pipeline estan en pixeles, aunque los
  plots pueden mostrar ticks en arcosegundos.
- Los parametros derivados, como `drot_posang_deg` o `xcorr_stripe_angle_deg`,
  se calculan dentro de `00_config` y luego se guardan en `config.json`.

## Flujo General De `00_config`

1. Define identidad del run: `RUN_ID`, `TARGET_NAME`, carpetas de salida y
   lista de cubos.
2. Construye el diccionario `CFG` con los parametros base.
3. Agrega parametros derivados para xcorr, rotacion, paralelizacion y Stage01.
4. Valida consistencia: longitudes por cubo, unidades, radios, ejes y valores
   positivos.
5. Verifica rapidamente que los FITS existen.
6. Guarda `CFG` y metadata en `runs/<RUN_ID>/config/config.json`.

## Variables Del Notebook Que No Son `CFG`

Estas variables existen en `00_config`, pero no todas quedan como claves
directas dentro de `CFG`.

| Variable | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `RUN_ID` | `LkCa_15` | Nombre interno del experimento. Define `runs/LkCa_15/`. | Al iniciar un nuevo objeto, configuracion o version de prueba que deba tener salidas separadas. |
| `PROJECT_ROOT` | `Path(".").resolve()` | Carpeta raiz del proyecto, donde viven los notebooks. | Solo si ejecutas el notebook desde otro directorio. |
| `DATA_DIR` | `/Users/ricardoramirez/Downloads/LkCa15_raw_cubes` | Carpeta donde estan los cubos crudos. | Si cambias de dataset o mueves los FITS. |
| `RUNS_DIR` | `PROJECT_ROOT / "runs"` | Carpeta general para salidas por run. | Casi nunca; solo si quieres otro arbol de salidas. |
| `WORKDIR` | `RUNS_DIR / RUN_ID` | Carpeta de trabajo del run activo. | Se actualiza automaticamente al cambiar `RUN_ID`. |
| `CONFIG_DIR` | `WORKDIR / "config"` | Carpeta donde se guarda `config.json`. | No conviene cambiarlo sin ajustar notebooks posteriores. |
| `STAGE_DIR` | `WORKDIR / "stages"` | FITS, NPY y productos intermedios de cada etapa. | No conviene cambiarlo sin ajustar notebooks posteriores. |
| `PLOT_DIR` | `WORKDIR / "plots"` | Figuras de diagnostico. | Si quieres separar plots fuera del run. |
| `TABLE_DIR` | `WORKDIR / "tables"` | CSVs y tablas de diagnostico. | Si quieres separar tablas fuera del run. |
| `LOG_DIR` | `WORKDIR / "logs"` | Carpeta prevista para logs. | Si agregas logging formal. |
| `CUBE_FILES` | 32 archivos FITS | Lista explicita de cubos crudos MUSE. El orden importa porque varias etapas reportan indices de cubo. | Al agregar/quitar exposiciones o cambiar de objeto. |
| `TARGET_NAME` | `LkCa_15` | Nombre fisico del objeto. Se guarda en FITS/QC. | Al cambiar de objeto. |
| `DATA_EXT` | `1` | Extension FITS que contiene el cubo de ciencia. En estos datos, el header primario esta en 0 y los datos en 1. | Si otro producto FITS guarda el cubo en otra extension. |
| `STAGE01_PROFILE` | `maoppy_refined` | Perfil que define centering, shift espacial y grilla espectral para Stage01. | Para comparar un flujo rapido/interpolacion minima contra una reduccion mas fina. |

## Parametros Base Del Dataset

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `target_name` | `LkCa_15` | Nombre del objeto observado. Se copia a headers, QC y reportes. | Al procesar otro objetivo. |
| `run_id` | `LkCa_15` | Identificador del run. Define la carpeta `runs/<run_id>`. | Al crear una version independiente de procesamiento. |
| `data_ext` | `1` | Extension FITS usada para leer los cubos de ciencia. | Si el formato FITS del dataset cambia. |
| `cube_files` | 32 rutas | Lista completa de cubos crudos. | Al seleccionar otro conjunto de exposiciones. |
| `crop_npix` | `50` | Tamano del recorte espacial alrededor de la estrella: `50 x 50` pixeles. | Si necesitas incluir mas campo, objetos externos o diagnosticos de halo. Al cambiarlo, hay que recalcular productos desde Stage01. |

## Consistencia Del Crop Y Productos Guardados

Cambiar `crop_npix` no modifica automaticamente los FITS, NPY o QC ya escritos
en `runs/<RUN_ID>/stages`. Por ejemplo, si `config.json` dice `crop_npix=50`
pero `stage03_fakecont_cube_stack.fits` todavia fue creado con `40 x 40`, el
pipeline estaria mezclando coordenadas y centros incompatibles.

Para evitarlo, varios notebooks importan `muse_crop_checks.py` y comparan la
forma espacial de los productos cargados contra `CFG["crop_npix"]`. Si detectan
una diferencia, imprimen un aviso como:

```text
WARNING: Stage03 cube stack spatial shape is (40, 40), but current
CFG['crop_npix'] expects (50, 50). This product may come from an older crop.
```

En etapas donde una coordenada vieja seria peligrosa, el chequeo es estricto y
detiene la celda. Esto ocurre, por ejemplo, cuando `04c_fakecont` intenta usar
centros Moffat medidos con otro crop, cuando `06_inject_halpha_signal` lee la
posicion de referencia desde un `stage04_qc` antiguo, o cuando `05` usa imagenes
Stage04 para extraer aperturas.

## Rango Espectral Y Lineas

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `drop_wave_min_A` | `5780.0` | Inicio del rango contaminado por Na-LGS que se excluye. Unidad: Angstrom. | Si el rango contaminado cambia o si quieres diagnosticarlo. |
| `drop_wave_max_A` | `6050.0` | Fin del rango Na-LGS excluido. Unidad: Angstrom. | Igual que `drop_wave_min_A`. |
| `halpha_A` | `6562.8` | Longitud de onda de referencia de H alpha. Se usa para excluir lineas fuertes y centrar diagnosticos. | Si analizas otra linea o si quieres ajustar un reposo distinto. |
| `ha_channels_A` | `[6560.96, 6562.21, 6563.46]` | Canales nominales usados para construir imagen H alpha en Stage04. | Si el objeto tiene corrimiento radial o si quieres usar otros canales. |
| `hb_channels_A` | `[4860.96]` | Canal nominal usado para H beta. | Si quieres usar mas canales o ajustar por corrimiento. |
| `line_exclude_halfwidth_A` | `2.0` | Semiancho, en Angstrom, para excluir lineas fuertes durante xcorr. | Si xcorr se contamina por senales de linea o si quieres proteger ventanas mas anchas. |

## Cross-Correlation Y Correccion Por Stripes

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `xcorr_nstripes` | `6` | Numero de franjas por cubo para estimar/corregir shifts espectrales. | Si las variaciones espaciales son mas finas o mas suaves. |
| `xcorr_wmin_A` | `4650.0` | Longitud minima usada para xcorr. | Si quieres restringir xcorr a una zona espectral mas estable. |
| `xcorr_wmax_A` | `9300.0` | Longitud maxima usada para xcorr. | Igual que `xcorr_wmin_A`. |
| `xcorr_max_lag_ch` | `6` | Maximo desplazamiento permitido en canales espectrales. | Si esperas shifts mas grandes o quieres evitar soluciones espurias. |
| `xcorr_exclude_strong_line` | `True` | Excluye lineas fuertes, como H alpha, de la correlacion. | Normalmente debe quedar `True` si buscas senales de linea. |
| `xcorr_exclude_nalgs` | `True` | Excluye la region Na-LGS definida por `nalgs_wmin_A` y `nalgs_wmax_A`. | Para diagnosticar el impacto de esa region o si no existe contaminacion Na-LGS. |
| `nalgs_wmin_A` | `5780.0` | Inicio del rango Na-LGS excluido en xcorr. | Si cambia el rango instrumental contaminado. |
| `nalgs_wmax_A` | `6050.0` | Fin del rango Na-LGS excluido en xcorr. | Igual que `nalgs_wmin_A`. |
| `xcorr_shift_estimator` | `spaxel_map_region_median` | Metodo para resumir shifts por region. `stripe_median_spectrum` combina espectros; `spaxel_map_region_median` estima un mapa de dz y resume por franja. | Cambiarlo para comparar robustez o velocidad. |
| `xcorr_save_spaxel_shiftmaps` | `True` | Guarda mapas spaxel-wise de shifts cuando estan disponibles. | Apagar si quieres ahorrar disco. |
| `xcorr_n_jobs` | `8` | Numero de workers para partes paralelizables de xcorr. | Ajustar segun CPU/RAM. |
| `xcorr_diag_n_jobs` | `8` | Workers para diagnosticos de xcorr. | Igual que `xcorr_n_jobs`. |

## Rotacion DROT Y Geometria De Stripes

El header `HIERARCH ESO INS DROT POSANG` esta en la extension 0, aunque los
datos del cubo estan en la extension 1. `00_config` lee ese angulo y aplica un
offset de `90 deg`, porque se observo que la orientacion aplicada necesitaba ese
desfase.

Importante: el angulo aplicado se reduce modulo `180 deg` porque define el eje
de split/proyeccion. Sin embargo, los rangos manuales y los grupos de referencia
se separan por `DROT POSANG` completo modulo `360 deg`, ya que dos cubos con el
mismo split aplicado, por ejemplo `DROT=0` y `DROT=180`, pueden mostrar patrones
de stripes distintos.

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `drot_posang_header_ext` | `0` | Extension FITS donde se busca DROT POSANG. | Si otro dataset guarda DROT en otra extension. |
| `drot_posang_header_keys` | `["HIERARCH ESO INS DROT POSANG", "ESO INS DROT POSANG"]` | Alias aceptados para leer la rotacion instrumental. | Si cambia el nombre de keyword en el header. |
| `drot_posang_deg` | 32 valores | Rotacion leida por cubo. Actual: grupos en `0, 45, 90, 135, 180, 225, 270, 315 deg`. | Es derivado; no se edita normalmente. |
| `drot_posang_header_keys_found` | 32 entradas | Keyword realmente encontrada en cada cubo. | Es diagnostico. |
| `xcorr_use_drot_posang_for_stripes` | `True` | Usa DROT POSANG para definir la geometria por cubo. | Apagar solo para forzar una geometria generica/manual. |
| `xcorr_stripe_angle_offset_deg` | `90.0` | Offset aplicado: `angle = (DROT + 90) % 180`. | Si se verifica otro desfase entre header y geometria real. |
| `xcorr_stripe_angle_deg` | 32 valores | Angulo de split/proyeccion usado para stripes. `0` = stripes verticales, `90` = horizontales, otros = oblicuos. | Es derivado de DROT y offset; editar solo si fuerzas geometria manual. |
| `xcorr_stripe_angle_convention` | `split_axis` | Declara que el angulo representa el eje de split/proyeccion para dividir franjas. | Mantener salvo que se cambie la convencion del codigo de Stage02. |
| `xcorr_stripe_orientation` | 32 etiquetas | Etiquetas simplificadas: `vertical`, `horizontal` o `angled`. Sirven para compatibilidad y diagnostico. | Es derivado; no editar normalmente. |
| `xcorr_stripe_geometry_grouping` | `drot_posang_360` | Indica que las plantillas manuales se eligen por DROT completo, no solo por el split modulo 180. | Mantener para LkCa 15; cambiar solo si el patron realmente se repite cada 180 deg. |
| `xcorr_stripe_group_key` | 32 valores | Llave usada por Stage02 para seleccionar referencias y correr la correccion por grupos, por ejemplo `drot_180_split_90`. | Es derivado; revisarlo si se sospecha mezcla de rotaciones. |
| `xcorr_stripe_base_ranges_by_drot_posang` | 8 plantillas | Rangos editables por rotacion instrumental: `0, 45, ..., 315 deg`. Aqui se ajustan los cortes cuando el patron cambia al volver al mismo split. | Editar con ayuda de `02c_define_xcorr_stripe_ranges_template`. |
| `xcorr_stripe_base_ranges_by_cube` | 32 listas | Plantilla base ya expandida a cada cubo segun su DROT. | Es derivado de `xcorr_stripe_base_ranges_by_drot_posang`. |
| `xcorr_stripe_ranges_per_cube` | 32 listas | Rangos finales usados por Stage02. En stripes oblicuos, el ultimo rango puede extenderse al span proyectado completo para cubrir las esquinas. | Revisar si `02b` o `02c` muestran cobertura incompleta o limites incorrectos. |
| `xcorr_rotation_k90` | `None` | Clave antigua para rotaciones multiplos de 90 grados. Ahora esta deprecada. | No usar salvo compatibilidad con notebooks viejos. |

Plantillas base actuales para `crop_npix = 50`:

```python
0 deg:   [[0, 14], [14, 18], [18, 30], [30, 31], [31, 40], [40, 50]]
45 deg:  [[0, 14], [14, 15], [15, 27], [27, 28], [28, 40], [40, 50]]
90 deg:  [[0, 11], [11, 20], [20, 26], [26, 33], [33, 43], [43, 50]]
135 deg: [[0, 14], [14, 15], [15, 27], [27, 28], [28, 40], [40, 50]]
180 deg: [[0, 8],  [8, 19],  [19, 26], [26, 33], [33, 34], [34, 50]]
225 deg: [[0, 14], [14, 15], [15, 27], [27, 28], [28, 40], [40, 50]]
270 deg: [[0, 11], [11, 19], [19, 26], [26, 32], [32, 43], [43, 50]]
315 deg: [[0, 14], [14, 15], [15, 27], [27, 28], [28, 40], [40, 50]]
```

Estas plantillas fueron desplazadas desde las pruebas con crop `40 x 40`. Deben
revisarse visualmente con `02c_define_xcorr_stripe_ranges_template.ipynb` cuando
cambie el crop, el centrado de Stage01 o la estructura de stripes.

## Fake Continuum

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `kernel_230_is_sigma` | `True` | Interpreta `kernel_230_value` como sigma del suavizado/continuo, no necesariamente como ancho literal. | Si el codigo de fake continuum cambia la interpretacion del kernel. |
| `kernel_230_value` | `230` | Escala espectral del fake continuum, en canales bajo la convencion actual. | Si el continuo queda sub/sobre suavizado. |
| `stage03_n_jobs` | `8` | Workers para Stage03 fake continuum. | Ajustar segun CPU/RAM. |

## Extraccion Por Exposicion (musepipe C7)

| clave | por defecto | que hace |
|---|---|---|
| `x06_apertures` | las de C2 (`x01_apertures`) | aperturas a extraer; se LEEN del config resuelto de C2 |
| `x06_annulus_bkg_px` | el de C2 | anillo de fondo `(r_in, r_out, exclusion)` |
| `x06_n_controls` | el de C2 (`x01_control_apertures`; 8 sin el) | posiciones de control al mismo radio; con 38, 33 controles, los de C2 (cambio 15 de la re-corrida final; antes 8 siempre, 7 controles). E4b: `x06b_n_controls`, igual |
| `x06_group_by` | `none` | `none` o `night`: un producto por noche |
| `x06_combine` | `invvar` | `invvar` / `exptime` / `equal` / `sum` (ver spec C7) |
| `x06_weight_band_A` | `[8600, 9000]` | banda donde se miden los pesos; **no** puede ser la que se mide |
| `x06_sigma_shrink` | `none` | cómo se estima la σ_i de `invvar`: `none` (sus controles tal cual), `night` (la σ cruda de su noche, apcorr_i intacta) o `auto` (encogida en la fracción que χ²_k no explica; λ por noche en el QC). Los n_eff de los tres modos se publican siempre |
| `x06_max_workers` | 4 | el techo lo pone la memoria (un cubo alineado por worker) |
| `x06_flux_convention` | la del run | `normrad` o `total` |
| `x06_wframe` | — | marco de lambda declarado, por delante del QC de A4 |

## C2 Por Exposicion (`musepipe/stages/stage_x01_perexp.py`, cambio 1 de la re-corrida final)

Sin `x01_extraction`, C2 hace lo de siempre (cubo combinado). Con `per_exposure` mide el compañero y los mismos
controles de C2 en cada exposicion (caja de `x01_apertures`, anillo de `x01_annulus_bkg_px`, apcorr del modelo de
PSF de esa exposicion en `psf_model_mixture.json`) y combina las MEDIDAS; escribe los mismos productos de C2. El
error es empirico (controles combinados); `STAT` no se usa. Con `x01_perexp_response` divide el compañero y los
controles por la respuesta R(λ) (cambio 3, abajo). `x01_extraction_inputs` (la E4 de siempre) se niega en este modo.
El producto declara `EXTRMODE = per_exposure`, y su `INCUBESH` es el sha del plan de exposiciones, no el de un cubo.
D1 lo acepta así (cambio 13): no lo compara con los cubos, lo declara en sus avisos y en `per_exposure_inputs` de su
QC, y sigue exigiendo un solo cubo combinado a los otros cinco (referencia: `optimal_ls`; C1b, como siempre, declarado).

| clave | por defecto | que hace |
|---|---|---|
| `x01_extraction` | `combined_cube` | `combined_cube` o `per_exposure`; otro valor es un error |
| `x01_perexp_exclude` | `[]` | `exposure_id` que no entran; uno que el plan no tenga es un error |
| `x01_perexp_weight_law` | `plan` | `plan` (el `weight` del plan del combinado), `explicit` o `filter_band` |
| `x01_perexp_weights` | — | `{exposure_id: peso}` para `explicit`: exactamente las exposiciones usadas |
| `x01_perexp_filter_reference` | — | espectro de D2 (`spec_calibrated_aperture_object.fits`) del que `filter_band` toma λ, `flux_err_stat` y los canales buenos de E1; obligatorio para esa ley, con su sha en el QC |
| `x01_perexp_filter_bands_A` | `[[6330, 6530], [6600, 6780]]` | bandas de centros del filtro (la banda vecina de Hα, decision 9 del 18-12) |
| `x01_perexp_filter_step_A` | `12` | paso entre centros, extremos incluidos (33 centros) |
| `x01_perexp_filter_window_A` | `[6290, 6840]` | canales donde se quita el continuo y se filtra (440) |
| `x01_perexp_filter_fwhm_A` | la LSF de E1 (`h01_lsf_fwhm_A` → A4) | FWHM del filtro |
| `x01_perexp_max_workers` | 4 | exposiciones en paralelo (un cubo alineado por hilo) |

La respuesta R(λ) (`musepipe/response.py`, cambio 3 de la re-corrida final). Una fuente falsa, la primaria de cada
exposicion ⊗ su borron (`musepipe/blur.py`, cambio 2), normalizada con la primaria del cubo combinado
(`stage02_xcorr_cube_stack.fits`, suma dentro de `norm_radius_px` de `psf_model.json`) y con el brillo del compañero,
se pone en cada control con la fase del compañero y se mide igual que el: R = (con − sin) · apcorr_normrad / S,
combinada con los mismos pesos y mediana de los controles; canales con R no finita, ≤ 0.2 o ≥ 5, interpolados. Se
dividen `flux`, `control_spectra` y la σ empirica; `raw_flux` y `control_spectra_raw` no. Los arrays van a
`spec_aperture_response.npz` y el QC lo declara en `extraction.response_division`. Pedirla en el modo del cubo
combinado es un error.

| clave | por defecto | que hace |
|---|---|---|
| `x01_perexp_response` | `false` | `true` divide por R; otro valor que no sea booleano es un error |
| `x01_perexp_response_source_spectrum` | — | espectro de PSF fitting (`spec_psffit_object.fits`) del que sale el brillo S del compañero (flux/apcorr, mediana corrida de 81 canales, suelo del 5 % de su mediana en 8400–8900 Å); obligatorio con la respuesta (C4 corre despues de C2), con su sha en el QC |
| `x01_perexp_response_center` | `"centroid"` (sin la clave) | de donde sale el centro de la primaria del combinado que coloca la fuente (cambio 18, 23-12). `"centroid"`: centroide de disco en 6300–9350 Å. `"companion_fit"`: la banda, el sello y el ajuste de PSF con que C1p midio al compañero; pide `companion_position_from = "psf"` y el mismo `psf_model.json` que uso C1p. Con `"centroid"` la fuente cae a ~0.3 px del compañero en los dos runs finales del 19-12. E4r lee la misma clave |
| `x01_perexp_blur_band_A` | `[8400, 8900]` | banda en que se mide el borron de cada exposicion |
| `x01_perexp_blur_fwhm_max_px` | `2.0` | por encima de este FWHM del borron (o sin ajuste) la exposicion toma la mediana de su noche |

## D2: Resta De La Media De Los Controles (`stage_x11_calibrate.py`, cambio 4 de la re-corrida final)

Sin `x11_subtract_control_mean`, D2 hace lo de siempre. Con una lista de metodos, a cada uno de ellos:

- al compañero se le resta, canal a canal, la media (`nanmean`) de sus controles calibrados, antes del continuo y
  de los sistematicos (`cont_runmed`, `cont_poly` y `sys_*` salen del flujo restado);
- el error de esa media, SD (ddof 1) de los controles / sqrt(n) por canal y suavizado como `flux_err_stat`, va en
  cuadratura en `flux_err_stat` y por tanto en `flux_err_total` (columnas nuevas `control_mean` y
  `err_control_mean`; fila `control_mean` del presupuesto; cabecera `CTRLSUB`). `flux_err_emp` sigue siendo el de su etapa C (C2-C6), sin ella;
- a cada control se le resta la media de los OTROS n − 1: su media queda en 0 y su dispersion entre controles sube
  exactamente n/(n − 1). Esos son los `control_spectra` de `spec_calibrated_<metodo>_controls.npz` que leen E1, E2
  y G2; los de antes van en el mismo npz (`control_spectra_before_mean_subtraction`, con `control_mean` y
  `control_mean_err`). `continuum_bias` sale de los controles restados (~0).

Un canal con flujo y menos de 2 controles finitos es un error. El QC lo declara en `control_mean_subtraction`.
Decisiones f, 3 y 4 del plan de la re-corrida final (18-12); en los runs finales, solo `aperture` (decision 8, A2:
los otros esquemas de la Tabla 3, como hoy).

| clave | por defecto | que hace |
|---|---|---|
| `x11_subtract_control_mean` | — | lista de metodos de C2-C6 (p. ej. `["aperture"]`); `[]` = nada; otro valor, un metodo desconocido o repetido es un error |

**El sesgo del fondo con R (cambio 6).** La fila `background_selfsub` del presupuesto de D2 dice hoy «declarado, no
aplicado» (`x11_bkg_selfsub_frac`, el termino B, medido sin R). Si el producto de C2 de un metodo trae `RESPDIV` (C2 por
exposicion dividido por R, cambio 3), su fila es `applied_via_response`: R se mide con la misma caja y el mismo anillo y
corrige lo que el anillo se come de las alas; `value` va vacio y el valor declarado, si lo hay, viaja como
`declared_value_superseded`, sin aplicarse. Sin `RESPDIV`, la fila de siempre.

## E4r: Rendimiento De Hα Con La Fuente De R (`stage_h04r_response_injection.py`, cambio 5 de la re-corrida final)

Etapa opcional entre E1 y E3 (`docs/spec_E4r_codex_response_injection.md`). Con C2 por exposicion, la E4 de siempre deja fuera a Aperture
(cambio 16): mide los otros cinco esquemas sobre el cubo, inyecta el continuo de los esquemas del cubo y declara
`methods_skipped` en su QC (su jerarquia V4, que compara con Aperture, queda `not_applicable`); pedirle Aperture en
`h04_methods` en ese modo es un error. El rendimiento de Aperture es el de E4r. Necesita C2 por exposicion con la
respuesta, D2 y E1. Inyecta una linea con la fuente de R en los controles de cada exposicion, combina con los pesos de
C2, divide por la R de C2 y mide T con el filtro de E1; su error es T ⊕ q (q = R sin borron / con borron − 1 en Hα).

| clave | por defecto | que hace |
|---|---|---|
| `h04r_apply_to_methods` | — | lista de metodos cuyo throughput E3 y G2 toman de E4r (solo `["aperture"]`); sin la clave, de E4. Sin E4r o con su `status` distinto de `pass`, E3 y G2 paran |
| `h04r_window_A` | `[6290, 6840]` | canales donde se inyecta y se filtra |
| `h04r_snr_grid` | `[3, 5, 10, 20]` | niveles: z × la SD del filtro sobre los controles de C2 |
| `h04r_template_width_factors` | `[1, 2]` | FWHM de la linea y del filtro = LSF × factor (tienen que cubrir `h03_template_width_factors`) |
| `h04r_blur_band_A` | `[6547.8, 6577.8]` | banda en que se mide q (mediana de R sin y con borron) |
| `h04r_line_center_A` | el pico de Aperture de E1 (`peak_wave_lsf1_A`) | centro de la linea, en el eje de D2 |
| `h04r_max_workers` | `x01_perexp_max_workers` | exposiciones en paralelo |

## G2/G3: El Error De Hα Con T ⊕ q De E4r (cambio 9 de la re-corrida final)

Sin knob propio: actua cuando el throughput del metodo canonico sale de E4r (`h04r_apply_to_methods`). Autor, 20-12:
«q de E4r en G2 y G3» (en vez del 5 % declarado del plan). G2 deja en su QC `throughput_err_frac` (err / T de E4r, con
err = T ⊕ q) y `halpha_flux_err_total` (`flux_fit_err` ⊕ `throughput_err_frac` × `flux_fit`); el throughput no divide a
`flux_fit`, pero su error es el de la correccion que C2 ya hizo al dividir por R. G3 lo propaga: el L_acc de Hα (y el
combinado, por el peso de Hα en la combinacion) lleva el error del ajuste en `err_stat_lo/hi` y el de T ⊕ q en
`err_sys`, y el Monte Carlo de Ṁ muestrea ademas el flujo (despues de los sorteos de siempre). La variante V5 (M, R del
config) no lleva ese termino. Sin E4r, G2 y G3 al bit. Una cota de Hα (de E3) no cambia: E3 ya lleva T ⊕ q.

Medido en el espejo de la noche (sin escribir): 12 b, Hα 2254 ± 167 ⊕ 101 (q 4.5 %) = ± 195 (8.6 %); L_acc ± 8.3 %
(estadistico) ± 5.1 % (sistematico); el 16–84 % de Ṁ, +1 % en dex. 42B b: nada (Hα es una cota).

## E3: Throughput Al Flujo Del Umbral O Del Limite (`stage_h03_limits.py`, cambio 8 de la re-corrida final)

La 2.ª auditoria (H5, 25-11) encontro que el eje `input_snr` de la tabla de E4 no esta en σ del ruido: `sigma_flux` es
el 1 % del flujo de la inyeccion de calibracion, asi que el S/N del umbral (3.6) o del limite (4.5) cae en flujos 3–4
veces mayores que los del umbral o del limite. Con el knob, E3 lee el throughput en el flujo inyectado, al flujo
estadistico de cada fila (`f_stat_99`, antes de dividir por el throughput), en las unidades nativas del producto.
`snr_for_throughput` sigue siendo el S/N del umbral o del limite; el flujo va en `throughput_source`, y el eje en el
QC (`throughput_axis`).

| clave | por defecto | que hace |
|---|---|---|
| `h03_throughput_axis` | `"snr"` (sin la clave) | `"injected_flux"`: E3 interpola el throughput de E4 en `injected_flux` y el de E4r en `line_flux` |

Medido en los runs del paper (sin escribir): limite de 42B b (PSF fitting) 5.301 → 5.343e-18 (+0.78 %); umbral de
12 b (PSF fitting) 3.748 → 3.802e-18 (+1.44 %); los seis esquemas, 0.0…+1.4 %. Con E4r (Aperture por exposicion)
no cambia: su T es plano.

## C1p: Posicion Del Compañero Con La PSF De MUSE (`stage_c1p_psf_position.py`, cambio 7 de la re-corrida final)

Etapa opcional tras C1 (`docs/spec_C1p_codex_psf_position.md`). Rehace la imagen residual de B3 con sus funciones
(exige que B3 vuelva a dar la posicion de su QC a ≤ 1e-6 px) y ajusta ahi la PSF de C1 + fondo en el sello de B3.
Escribe `stage_c1p_psf_position_qc.json`, una copia del QC de B3 con la posicion nueva del compañero. Usa la config
resuelta de B3 (`stage01c_*`) para rehacer la imagen.

| clave | por defecto | que hace |
|---|---|---|
| `companion_position_from` | `"b3"` (sin la clave) | `"psf"`: C1b, C2–C7, E1b, E2, E4, E4b y E4r leen el documento de C1p; si falta, paran. Con `"psf"` y ademas `x01_positions_qc` o `x03_positions_qc`, paran (ambiguo). C1 lee siempre el de B3 |
| `c1p_stamp_half_size_px` | `stage01c_centroid_stamp_half_size` (4) | semilado del sello del ajuste |
| `c1p_background` | `"constant"` | fondo del ajuste: `"constant"` (como B3) o `"plane"` (constante + gradiente) |
| `c1p_max_shift_px` | `0.5` | si la PSF pone al compañero mas lejos de B3, la etapa para |

No se actualizan (son de B3): la astrometria (separacion y PA), los centroides cromaticos, la fuente de campo y la
primaria; tampoco los leen distinto E3 (separacion), G4 ni el diagnostico de halo de D2 (`unsubtracted_aperture_reference`).

## G1: La Covarianza Con Los Controles Del Metodo Canonico (`scripts/run_g1.py`, cambio 14 de la re-corrida final)

Sin knob propio. G1 saca la covarianza espectral (`g1_channel_covariance.npz`, la que lee G3 en
`musepipe/models/observed.py`) de los controles del metodo canonico: `x11_canonical_method`, o `canonical_method`, del
config del run (el mismo orden que D2; G1 corre antes que D1 y D2 y no puede leer el QC de D2). Sin ninguna de las dos,
`psffit`, como siempre. Los ficheros son los de D1 (`spec_<metodo>_controls.npz`). El QC declara
`covariance.controls_method`, `covariance.controls_method_source` e `inputs.controls`. Medido el 2026-12-21: n_eff/n
0.729 (12 b) y 0.687 (42B b) con psffit, 0.740 y 0.697 con Aperture del cubo, 0.734 y 0.704 con Aperture por exposicion.

## G3: El Modelo En Los Mismos Canales Que El Dato (`musepipe/models/observed.py`, cambio 19 de la re-corrida final)

| Parametro | Valor por defecto | Que hace |
|---|---|---|
| `g3_binned_model` | `"bin_edges"` (sin la clave) | como se lleva la plantilla a los bins del ajuste binado de G3 (la puerta de bondad, `g3_gof_bin_channels`, y la calibracion de su umbral). `"bin_edges"`: la plantilla se promedia sobre bins cuyos bordes son los puntos medios entre los centros de los bins que quedan; junto a un hueco (banda telurica, bin caido) o en un bin con canales enmascarados (una ventana de linea) el modelo y el dato no cubren los mismos canales. `"same_channels"`: la plantilla se prepara en la rejilla de canales y se promedia, en cada bin, sobre los canales cuya media es el dato. Otro valor es un error |

El dato binado no cambia, ni el ajuste canal a canal (el que da el tipo), ni el ajuste de atmosferas (`fit_grid_3d`, que
sigue con la receta de siempre). Con la clave el QC de la etapa lleva `binned_model` y la calibracion `model_binning`;
sin ella, el QC de siempre. Medido el 2026-12-27 fuera de los runs (`~/muse_sesion_20261227/bondad_mismos_canales/`,
regla sellada): una plantilla binada como un dato y comparada consigo misma da chi2 = 0 solo con `"same_channels"`; en
ROXs 12 b la plantilla M8 pasa de chi2_nu 3.77 (umbral 3.25, no pasa) a 2.09 (umbral 2.62, pasa); en ROXs 42B b, de 3.88
(2.24) a 3.30 (2.09), no pasa. Los runs finales del 23-12 no llevan la clave.

## Sustraccion De Halo Espectral (musepipe C5 SGF / C6 LPM)

Claves consumidas por `musepipe.halosub` y las etapas C5 (`stage_x04_sgf`) y
C6 (`stage_x05_lpm`) del plan `docs/2026-07-15_plan_integracion_halosub.md`.
Defaults congelados del paper Julo et al. 2025 (Tabla 1); cambiarlos en un run
real exige revision de la spec C5/C6 correspondiente.

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `halosub_flux_mask_lo` | `0.01` | Fraccion de Fmax bajo la cual un spaxel NO entra al espectro de referencia (demasiado ruidoso). | Campos muy poco iluminados donde queden pocos spaxels. |
| `halosub_flux_mask_hi` | `0.1` | Fraccion de Fmax sobre la cual un spaxel NO entra al espectro de referencia (nucleo saturado/distorsionado). | Estrellas debiles donde el halo util quede excluido. |
| `halosub_exclude_radius_px` | `3.0` | Radio de exclusion alrededor de fuentes conocidas (companera) al construir la referencia. | Companeras extensas o muy brillantes. |
| `halosub_wave_range_A` | `null` | Ventana espectral de trabajo; `null` = banda completa del cubo (notch Na-LGS ya descartado en B). `[6051, 7075]` reproduce la ventana del paper. | Solo para reproducir configuraciones de literatura. |
| `sgf_window` | `101` | Ventana (canales, impar) del filtro Savitzky-Golay del metodo SGF. | Nunca al vuelo; revision de spec C5. |
| `sgf_degree` | `1` | Orden del polinomio del filtro SG. | Nunca al vuelo; revision de spec C5. |
| `lpm_degree` | `4` | Grado de la modulacion de Legendre del metodo LPM. | Solo si el QC `lpm_degree_check` (energy-share) lo justifica, via revision de spec C6. |
| `lpm_masked_lines_A` | ventanas estandar | Lista `[centro_A, semiancho_A]` de lineas enmascaradas en el ajuste LPM (default: Halpha/Hbeta/OI de `STANDARD_LINE_WINDOWS_A`). | Targets con otras lineas de ciencia (p.ej. CaII, HeI tipo YSES1 b). |

## Productos De Imagen Y Geometria De Diagnostico

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `pixel_scale_mas` | `25.0` | Escala espacial MUSE NFM en milisegundos de arco por pixel. Equivale a `0.025 arcsec/pix`. | Si el instrumento/modo cambia. |
| `fig_convolve_sigma_px` | `2.0` | Sigma del suavizado gaussiano usado para mapas/figuras de linea. Unidad: pixeles. | Para plots mas/menos suavizados. |
| `apply_central_mask` | `True` | Enmascara visualmente el centro estelar en varios plots. | Apagar si quieres inspeccionar el centro. |
| `central_mask_radius_px` | `3` | Radio del mask central visual, en pixeles. | Si el nucleo saturado/artefactado es mas grande o mas pequeno. |
| `airy_ring_reference_radii_px` | `[9.0, 15.0]` | Radios de referencia para los anillos/annulus de diagnostico tipo Airy. Unidad: pixeles. | Ajustar si se redefine el annulus de comparacion con residuos PCA. |
| `reference_geometry_center_source` | `stage04c_fakecont_qc` | Fuente para el centro estelar usado por overlays. Opciones: `crop_center`, `stage04c_qc`, `stage04c_fakecont_qc`. | Cambiar si quieres centrar overlays en el centro geometrico o en otro QC. |
| `reference_geometry_center_yx` | `None` | Override manual del centro `[y, x]`. `None` usa `reference_geometry_center_source`. | Usar si quieres forzar un centro medido externo. |
| `reference_geometry_east_is_left` | `True` | Declara que, con el WCS actual, el eje x de imagen aumenta hacia oeste y este queda a la izquierda. Afecta conversion PA -> angulo de Matplotlib. | Cambiar si otro dataset tiene eje x orientado al este. |
| `reference_ring_color` | `black` | Color de los circulos/anillos de referencia en plots. | Ajuste visual. |

## Ejes Espaciales En Plots

Estos parametros cambian solo los ticks y labels de los plots; no cambian las
coordenadas internas, aperturas, circulos o elipses, que siguen en pixeles.

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `plot_spatial_axis_units` | `arcsec` | Unidad mostrada en ejes espaciales. Opciones: `pix`, `arcsec`, `deg`. | Usar `arcsec` para interpretacion astronomica; `pix` para debugging de aperturas. |
| `plot_spatial_axis_center_source` | `reference_geometry` | Centro cero de los ejes. `reference_geometry` usa el mismo centro de overlays; `crop_center` usa el centro geometrico del recorte. | Cambiar a `crop_center` para comparar contra pixeles puros del recorte. |
| `plot_spatial_axis_arcsec_decimals` | `2` | Numero de decimales al mostrar arcsec. | Subir a 3 si necesitas ver desplazamientos de pocos pixeles. |
| `plot_spatial_axis_arcsec_tick_step` | `0.25` | Separacion fija entre ticks cuando los ejes estan en arcsec. Con `0.25`, el centro queda marcado como `0.00` y los ticks son redondos. | Cambiar si quieres ticks mas densos (`0.10`) o mas espaciados (`0.50`). Usar `None` para volver a ticks automaticos. |
| `plot_spatial_axis_deg_decimals` | `5` | Numero de decimales si se muestran grados. | Normalmente no se usa para mapas tan pequenos; arcsec es mas legible. |
| `plot_spatial_axis_show_zero_lines` | `True` | Dibuja lineas punteadas finas en `x=0` e `y=0` para marcar el centro usado por los ejes. | Apagar si las lineas interfieren con una figura final. |

Conversion actual:

```text
25 mas/pix = 0.025 arcsec/pix = 6.944444e-06 deg/pix
10 pix = 0.25 arcsec
```

## Referencias De Disco LkCa 15

Estas referencias se dibujan como elipses proyectadas en plots de Stage04. Son
overlays de diagnostico: no alteran datos ni seleccion de cubos.

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `disk_reference_enabled` | `True` | Activa/desactiva globalmente todos los overlays de disco. | Poner `False` si quieres plots sin elipses de disco. |
| `disk_reference_color` | `black` | Color por defecto para elipses de disco. | Ajuste visual. |
| `disk_reference_source` | Gardner et al. 2025 | Fuente bibliografica de las referencias B43/B69. | Si actualizas parametros desde otra publicacion. |
| `disk_reference_ellipses` | B43 y B69 activas | Lista de elipses opcionales. Cada entrada tiene `label`, `enabled`, `semimajor_mas`, `inclination_deg`, `pa_deg`, `color`, `line_style`, `line_width`, `source`. | Para agregar/quitar anillos del disco. |
| `disk_reference_label` | `LkCa 15 B43 dust ring` | Clave antigua para una sola referencia, mantenida por compatibilidad. | Preferir `disk_reference_ellipses` para cambios nuevos. |
| `disk_reference_semimajor_mas` | `267.6` | Semieje mayor B43 en mas, clave antigua. | Preferir la entrada B43 dentro de `disk_reference_ellipses`. |
| `disk_reference_inclination_deg` | `49.1` | Inclinacion B43, clave antigua. | Preferir `disk_reference_ellipses`. |
| `disk_reference_pa_deg` | `63.0` | PA B43, clave antigua. | Preferir `disk_reference_ellipses`. |

Entradas activas actuales:

| Label | Enabled | Semieje mayor | Inclinacion | PA | Estilo |
|---|---:|---:|---:|---:|---|
| `LkCa 15 B43 dust ring` | `True` | `267.6 mas` | `49.1 deg` | `63.0 deg` | negro `-.`, ancho `1.5` |
| `LkCa 15 B69 dust ring` | `True` | `434.2 mas` | `50.5 deg` | `61.7 deg` | negro solido, ancho `1.3` |

Conversion a pixeles usada por Stage04:

```python
semimajor_px = semimajor_mas / pixel_scale_mas
semiminor_px = semimajor_px * cos(inclination_deg)
matplotlib_angle = 90 + PA   # porque east_is_left=True
```

Con `pixel_scale_mas = 25`:

```text
B43: a=10.704 px, b=7.008 px, angle=153.0 deg
B69: a=17.368 px, b=11.047 px, angle=151.7 deg
```

## Aperturas Y Seleccion De Cubos

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `box_aperture_size_px` | `3` | Tamano por defecto de aperturas cuadradas, normalmente `3 x 3`. | Si el seeing/PSF o el objetivo requiere aperturas mas grandes. |
| `stage04_n_best_cubes` | `30` | Numero de cubos seleccionados como mejores en Stage04. Con 32 cubos, se usan los mejores 30. | Ajustar al numero de exposiciones utiles. |
| `stage04_n_reject_cubes` | `2` | Fallback: numero de cubos rechazados si `stage04_n_best_cubes` es `None`. | Usar si prefieres definir por rechazo en vez de seleccion directa. |

## Stage01: Centrado, Alineamiento Y Grilla Espectral

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `stage01_profile` | `maoppy_refined` | Perfil activo de Stage01. `maoppy_refined` usa centro MAOPPY, shifts subpixel y grilla comun. | Para pruebas rapidas, cambiar a `native_nointerp`. |
| `stage01_initial_crop_npix` | `160` | Recorte preliminar `160 x 160` usado solo para calcular la imagen white-light y el centro estelar antes del crop final. `None`/`0` desactiva este atajo y usa campo completo. | Cambiar si el centro cae fuera del recorte inicial o si necesitas depurar contra el campo completo. |
| `stage01_initial_crop_edge_guard_pix` | `12` | Margen de seguridad: si el centro estimado cae a menos de este numero de pixeles del borde del recorte preliminar, Stage01 recalcula ese cubo con campo completo. | Subirlo si sospechas que el recorte inicial esta demasiado justo; bajarlo si quieres evitar fallbacks. |
| `centering_method` | `maoppy` | Metodo de centrado estelar. | Usar `peak` si MAOPPY falla o para una prueba rapida. |
| `spatial_shift_mode` | `subpixel` | Forma de aplicar shifts espaciales. | `integer` evita interpolacion; `subpixel` alinea mejor. |
| `spectral_grid_mode` | `common_grid` | Grilla espectral usada al cargar/alinear cubos. | Cambiar si quieres conservar grillas nativas. |
| `maoppy_stamp_half_size` | `10` | Semitamano del stamp alrededor de la estrella para el ajuste MAOPPY. | Si el ajuste se queda sin contexto o incluye demasiado fondo. |
| `maoppy_max_nfev` | `120` | Numero maximo de evaluaciones del ajuste MAOPPY. | Subir si no converge; bajar para velocidad. |

## C1/C1b: Alcance De La PSF (por observacion) Y Resta Antes De Combinar

Desde 2026-08-15 la PSF se ajusta **por exposicion** y se entrega su mezcla; ver
`docs/spec_C1_v2_codex_chromatic_psf.md` y `docs/2026-08-15_psf_por_observacion.md`.

| Clave `CFG` | Valor por defecto | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `psf_scope` | `per_observation` | Donde se ajusta la PSF. `per_observation` ajusta cada exposicion **y** el combinado: `psf_model.json` pasa a ser la mezcla y el ajuste analitico se guarda al lado. `combined` reproduce el camino historico bit a bit. Un run sin exposiciones declaradas cae a `combined` diciendolo en el QC. | `combined` para reproducir un resultado antiguo o para un objeto que solo tiene el cubo combinado. |
| `psf_perobs_fit_weighting` | `stat` | Peso del ajuste **por exposicion**, independiente del `psf_fit_weighting` del combinado. El `relative` del combinado se eligio sobre un halo promediado sobre 29 exposiciones; en una sola ese halo es moteado y `stat` gana en toda la banda (133 % contra 310 % de residuo de anillo a 4800 A). | Solo con una medida que lo justifique, y anotandola. |
| `psf_perobs_fit_weight_cap` | `None` | Tope del peso relativo por exposicion. Solo tiene efecto con `psf_perobs_fit_weighting="relative"`. | Ver arriba. |
| `psf_perobs_max_workers` | `None` (→ 4) | Exposiciones ajustadas a la vez. Cada una sostiene su cubo alineado (~1.2 GB entre DATA y STAT), asi que el techo es la memoria, no la CPU. | Bajarlo en una maquina con poca RAM; subirlo con RAM de sobra. |
| `psf_mixture_as_combined_model` | `true` | Entregar la mezcla como `psf_model.json`. Es exacta por construccion para la razon nucleo/total del combinado (`sum(w*F25)/sum(w*Fbox3)`), verificado en ROXs 12 b a 7000 A: 5.40 contra 5.48 del cubo real. `false` entrega el ajuste analitico al combinado, que es el camino historico. | Para reproducir un resultado anterior. |
| `x02_psfsub_per_observation` | `true` | En C3, consumir el cubo residual de C1b (`cube_psfsub_perobs.fits`) en vez de restar la primaria del combinado. Si el cubo no esta, C3 resta como siempre y **abre issue** cuando el modelo es una mezcla. | `false` para forzar la resta sobre el combinado. |
| `x02_psfsub_cube_fits` | `stages/cube_psfsub_perobs.fits` | Ruta del cubo residual de C1b. | Solo para apuntar a un producto fuera del run. |

### E4/H04: con que PSF se inyecta, y en que convencion

| Clave `CFG` | Valor por defecto | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `h04_injection_norm_convention` | `norm_radius` | En que convencion se expresa `injected_flux`. `norm_radius` fija el flujo **dentro de `norm_radius_px`**, la misma que devuelven los extractores (NORMRAD), y con eso el throughput deja de depender del modelo de PSF. `frame` normaliza sobre todo el recorte: es el camino historico, y con el, cambiar el modelo de C1 movio el throughput de los **seis** metodos -6 % a la vez sin relacion con la calidad de la extraccion (medido 2026-08-17 en ROXs 12 b; la mezcla pone +9.0 % mas luz fuera de 25 px que el ajuste analitico). Con `frame` la perturbacion de PSF de E4 (+-10 % FWHM) es ademas **ciega** para un extractor que suma flujo. | `frame` solo para reproducir un throughput anterior al 2026-08-17. |
| `h04_injection_psf_model_json` | — (la misma que extrae) | Ruta a la PSF con la que **inyectar**, distinta de la que extrae. Con la misma en los dos lados (default) el throughput mide lo que pierde cada **metodo** dado un modelo, que es lo que E3 calibra. Fijando aqui una PSF de referencia comun se mide la fidelidad de **extraccion**, que es lo unico que permite comparar dos modelos entre si. | Para comparar dos modelos de PSF. |
| `h04_injection_psf_model` | — | Igual que la anterior pero con el documento en linea, no su ruta. | Tests y diagnosticos. |

El QC publica las dos PSF y la convencion en `psf_provenance`, porque el throughput
es dependiente del modelo y eso no puede quedar implicito.

### Diagnostico por exposicion (`musepipe/qc/perobs_spectra.py`)

Mide el espectro del companero en **cada** exposicion, con SU modelo de PSF, y publica la
dispersion entre ellas: N repeticiones independientes de la misma medida, que es la vara
con la que se lee si la barra de error de D2 es realista. No es una etapa de la cadena y no
esta en `stage_registry`: nada la consume. **El nivel absoluto no es el de la cadena** (sin
marco de B1, sin factor de flujo total empirico de A2, fondo de anillo en vez de 04b); lo
comun a las N exposiciones se cancela en la dispersion fraccional, que es lo que mide.
Se lanza con `python -m musepipe.qc.perobs_spectra --run-id <RUN>` y necesita C1 corrido con
`psf_scope=per_observation`.

| Clave `CFG` | Valor por defecto | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `perobs_spectra_apertures` | el `x01_apertures` del run | Aperturas medidas. Se **leen** de C2 en vez de copiarse: un literal aqui es lo que hizo que el primer notebook de C3 no reprodujera la cadena. | Para medir una apertura que C2 no usa. |
| `perobs_spectra_background` | `annulus` | Fondo por exposicion. `annulus` usa el anillo de C2 (`x01_annulus_bkg_px`); `none` no resta nada. El producto de 04b no sirve: se ajusta al combinado y no existe por exposicion. | `none` para ver el efecto del fondo sobre la dispersion. |
| `perobs_spectra_annulus_px` | el `x01_annulus_bkg_px` del run (→ `[8, 14, 30]`) | `(r_in, r_out, radio de exclusion de la primaria)` en px. | Con el companero mas cerca o mas lejos. |
| `perobs_spectra_psffit` | `true` | Medir tambien con psffit (el metodo canonico de la cadena). | `false` para una primera pasada barata: solo apertura. |
| `perobs_spectra_psffit_channel_step` | `10` | Submuestreo de canales del psffit. El ajuste por canal cuesta ~11 min por cubo; por N exposiciones son horas, y la dispersion es una cantidad de banda ancha. Es la misma perilla que el notebook debug de C4. | `1` para todos los canales, si sobra maquina. |
| `perobs_spectra_psffit_full_windows_A` | `[[6520, 6610]]` | Ventanas que van a resolucion completa pese al submuestreo. Por defecto, H alpha. | Anadir una linea que se quiera resolver. |
| `perobs_spectra_star_radius_px` / `perobs_spectra_comp_radius_px` | los `x03_*` del run (→ 20 / 12) | Radios de la region de ajuste del psffit. Se leen de C4. | Solo para diagnosticar. |
| `perobs_spectra_max_workers` | `4` | Exposiciones medidas a la vez. Cada una sostiene su cubo alineado. | Igual que `psf_perobs_max_workers`. |

## Stage06: Inyeccion Y Recuperacion PCA De H Alpha

Stage06 inyecta una senal H alpha artificial en los cubos fake-continuum y la
recupera despues de repetir la PCA. Esto mide throughput, sensibilidad y
consistencia de la deteccion cerca de la estrella.

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `stage06_pca_nominal_snr` | `3.0` | S/N nominal de la inyeccion guardada como producto principal. | Para guardar una inyeccion mas debil/fuerte como caso de inspeccion. |
| `stage06_pca_injection_snr_reference` | `pca_aperture_3x3` | Define que escala se interpreta como `1 sigma` para convertir S/N de entrada a flujo inyectado. | Cambiar a `pca_matched_filter` o `pre_pca_matched_filter` para comparar definiciones de ruido. |
| `stage06_reference_object_yx` | `None` | Coordenada manual `[y, x]` del objeto usado como referencia de separacion. `None` usa `stage04_qc`. | Usar solo si quieres forzar una posicion manual en el crop actual. |
| `stage06_reference_object_qc_key` | `c` | Llave dentro de `stage04_qc["detected_peaks"]` usada cuando `stage06_reference_object_yx=None`. | Cambiar a `b` u otra llave si el objeto de referencia no es `c`. |
| `stage06_pca_recovery_mode` | `realistic` | `realistic` mide flujo/ruido sobre residuales con controles al mismo radio; `deterministic` usa solo la transferencia de senal `delta`. | Usar `deterministic` para estudiar throughput puro; `realistic` para detectabilidad. |
| `stage06_3x3_image_scale_mode` | `sigma` | Modo de escala para los dos primeros plots 3x3. Opciones: `sigma`, `percentile`, `manual`. | Cambiar si necesitas afinar visualmente el ruido de continuo. |
| `stage06_3x3_image_scale_sigma` | `3.0` | Limite visual en multiplos de sigma cuando el modo es `sigma`. | Ajustar para ver detalles mas debiles/fuertes. |
| `stage06_3x3_image_scale_percent` | `99.0` | Percentil usado cuando el modo es `percentile`. | Ajustar si hay outliers o si la imagen queda saturada. |
| `stage06_3x3_image_manual_limits` | `{"with_noise": None, "delta": [-1, 1]}` | Limites manuales para los plots 3x3. | Usar cuando quieres comparar plots con la misma escala fija. |

### Stage 06 local-surface para objetos lejanos

Estas claves son opcionales. Si no existen, la etapa hereda la geometria y el
modelo local desde Stage 04b y usa los defaults indicados.

| Clave `CFG` | Default | Explicacion |
|---|---:|---|
| `stage06_local_injection_yx` | `None` | Posicion manual `[y,x]`; si es `None`, se calcula desde el objeto de referencia. |
| `stage06_local_reference_object_yx` | objetivo de Stage 04b | Objeto cuya separacion se replica. |
| `stage06_local_star_yx` | centro/config Stage 07b | Centro respecto del cual se conserva el radio. |
| `stage06_local_match_reference_separation` | `true` | Coloca la inyeccion al mismo radio que el objeto real. |
| `stage06_local_injection_pa_offset_deg` | `180` | Offset angular respecto del objeto de referencia. |
| `stage06_local_injection_snr_grid` | `[0,0.1,0.5,1,2,3,5]` | Grilla de S/N inyectado. |
| `stage06_local_nominal_snr` | `3` | Punto guardado en el FITS diagnostico nominal. |
| `stage06_local_injection_snr_reference` | `local_surface_matched_filter` | Escala de ruido usada para convertir S/N a flujo. |
| `stage06_local_recovery_mode` | `realistic` | `realistic` usa controles; `deterministic` usa el delta de transferencia. |
| `stage06_local_n_control_angles` | `12` | Numero de angulos candidatos para controles al mismo radio. |
| `stage06_local_control_exclude_pa_deg` | `30` | Exclusion angular alrededor de inyeccion y objeto real. |
| `stage06_local_diagnostic_halfwidth_A` | `75` | Semiancho minimo de la ventana diagnostica alrededor de Halpha. |
| `stage06_local_save_diagnostic_fits` | `true` | Guarda baseline, inyeccion nominal y delta compactos. |

### Stage 07: espectros de lineas de acrecion

Estas claves son opcionales. Las coordenadas y el modelo local se heredan de
Stage 04b cuando no se especifican.

| Clave `CFG` | Default | Explicacion |
|---|---:|---|
| `stage07_integrated_box_size` | `3` | Lado impar de la caja integrada para estrella y objeto. |
| `stage07_star_spectrum_yx` | centro/config | Posicion `[y,x]` para extraer el espectro estelar. |
| `stage07_use_local_control_apertures` | `true` | Activa controles con la misma separacion estrella-objeto. |
| `stage07_control_apertures` | `8` | Numero de angulos candidatos para controles. |
| `stage07_control_exclude_angle_deg` | `25` | Exclusion angular alrededor del objeto real. |
| `stage07_full_continuum_filter_A` | `80` | Ancho del filtro de mediana para vistas de espectro completo. |
| `stage07_line_window_half_width_A` | `18` | Semiancho mostrado en cada ventana de linea. |
| `stage07_line_integration_half_width_A` | `2.5` | Semiancho integrado para flujo y pico. |
| `stage07_line_continuum_inner_A` | `6` | Borde interior de las bandas de continuo. |
| `stage07_line_continuum_outer_A` | `16` | Borde exterior de las bandas de continuo. |
| `stage07_exclude_bad_line_candidates` | `true` | Excluye lineas centrales dentro de rangos espectrales malos de 04b. |
| `stage07_accretion_lines` | lista canonica de 24 lineas | Reemplazo opcional del catalogo de lineas. |

### Stage 08c: falsos positivos y efecto look-elsewhere

Stage 08c consume el NPZ y QC de Stage 8, extrae controles adicionales al
mismo radio y calibra máximos positivos de `snr_like`. No reemplaza ningún
producto Stage 8.

| Clave `CFG` | Default | Explicacion |
|---|---:|---|
| `stage08c_n_control_positions` | `36` | Numero de angulos candidatos; tras excluir el entorno del objeto produce 31 controles en ROXs12b. |
| `stage08c_object_exclude_angle_deg` | `25` | Exclusion angular alrededor del objeto real. |
| `stage08c_control_reference_exclude_angle_deg` | `15` | Al construir cada nulo leave-neighborhood-out, excluye controles vecinos. |
| `stage08c_control_margin_px` | `4` | Margen minimo respecto del borde espacial. |
| `stage08c_fap_levels` | `[0.10,0.05,0.01]` | Tasas globales solicitadas; las que quedan bajo la resolucion empirica se reportan como no resolubles. |
| `stage08c_top_n_peaks` | `10` | Numero de maximos del objeto guardados en la tabla de candidatos. |
| `stage08c_peak_min_separation_A` | `5` | Separacion espectral minima entre maximos rankeados. |
| `stage08c_halpha_A` | `6562.8` | Centro de la ventana Halpha predefinida. |
| `stage08c_halpha_half_width_A` | `5` | Semiancho de la busqueda local Halpha. |
| `stage08c_search_wavelength_min_A` | `None` | Limite azul opcional del barrido global. |
| `stage08c_search_wavelength_max_A` | `None` | Limite rojo opcional del barrido global. |

## Paralelizacion

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `xcorr_n_jobs` | `8` | Workers para xcorr. | Reducir si falta RAM; subir si hay CPU disponible. |
| `stage03_n_jobs` | `8` | Workers para fake continuum. | Igual que arriba. |
| `xcorr_diag_n_jobs` | `8` | Workers para diagnosticos xcorr. | Igual que arriba. |
| `stage04b_n_jobs` | `4` | Workers para Stage04b. Se limita a 4 para controlar memoria. | Subir con cuidado si la maquina lo soporta. |

## Opciones De Debug Y Escritura

| Clave `CFG` | Valor actual | Explicacion | Cuando cambiarlo |
|---|---:|---|---|
| `display_cube_for_plots` | `-1` | Cubo mostrado en algunos diagnosticos. `-1` suele significar seleccion automatica o ultimo cubo, dependiendo del notebook. | Para forzar inspeccion de un cubo especifico. |
| `save_intermediate_plots` | `True` | Guarda figuras intermedias. | Apagar para correr mas limpio/rapido. |
| `overwrite_existing_stage_files` | `True` | Permite sobrescribir productos previos. | Poner `False` para proteger salidas existentes. |

## Metadata Guardada Por `00_config`

Ademas de `config`, el JSON guarda `meta`:

| Campo `meta` | Explicacion |
|---|---|
| `created_utc` | Momento UTC en que se guardo el config. |
| `python_version` | Version de Python usada al ejecutar `00_config`. |
| `platform` | Plataforma/sistema operativo. |
| `project_root` | Ruta absoluta del proyecto. |
| `data_dir` | Ruta absoluta a los datos crudos. |
| `workdir` | Ruta absoluta del run activo. |

## Validaciones Importantes

`00_config` falla temprano si detecta inconsistencias:

- `cube_files` no puede estar vacio.
- `crop_npix` debe ser positivo.
- `drop_wave_min_A < drop_wave_max_A`.
- `kernel_230_value` debe ser positivo.
- `stage04_n_best_cubes` debe ser positivo si no es `None`.
- `stage04_n_reject_cubes` debe ser `>= 0`.
- `airy_ring_reference_radii_px` debe tener dos radios positivos y ordenados.
- `plot_spatial_axis_units` debe ser `pix`, `arcsec` o `deg`.
- `plot_spatial_axis_arcsec_tick_step` debe ser `None` o positivo.
- Cada elipse en `disk_reference_ellipses` debe tener semieje positivo,
  inclinacion `0 <= i < 90 deg` y PA finito.
- Los parametros por cubo, como orientaciones o rangos, deben tener longitud 1
  o longitud igual al numero de cubos.
- Los notebooks posteriores comparan `CFG["crop_npix"]` contra las formas
  guardadas en FITS/QC y avisan si un producto parece venir de un crop antiguo.

## Checklist Rapido Para Cambios Comunes

Cambiar de objeto:

1. Editar `RUN_ID`.
2. Editar `DATA_DIR`.
3. Editar `CUBE_FILES`.
4. Editar `TARGET_NAME`.
5. Revisar `disk_reference_ellipses` o apagar `disk_reference_enabled`.

Cambiar el recorte:

1. Editar `crop_npix`.
2. Revisar `xcorr_stripe_base_ranges_by_drot_posang`; para LkCa 15, los rangos
   actuales estan definidos para `crop_npix=50`.
3. Rerunear desde `01_load_align_crop.ipynb`; los productos Stage01/02/03/04 y
   QC anteriores no son compatibles con el nuevo crop.
4. Rerunear `04c_airy_ring_moffat_diagnostics.ipynb` y luego
   `04c_fakecont_airy_ring_moffat_diagnostics.ipynb` si se usan centros Moffat
   fijos.
5. Revisar manual peaks/aperturas en notebooks posteriores.
6. Revisar `reference_geometry_center_source`.

Cambiar diagnosticos de anillos:

1. Editar `airy_ring_reference_radii_px`.
2. Mantener en pixeles.
3. Rerunear notebooks de diagnostico que dependen de esos radios.

Cambiar ejes de plots:

1. Usar `plot_spatial_axis_units = "arcsec"` para ciencia.
2. Usar `"pix"` para debugging.
3. Usar `"deg"` solo si se requiere comparacion directa en grados.

Cambiar seleccion Stage04:

1. Editar `stage04_n_best_cubes`.
2. Si lo dejas `None`, se usa `N - stage04_n_reject_cubes`.
3. Verificar que los titulos de plots reporten `ncomp` y seleccion.
