# Especificación E2 v3 · `H02_artifact_tests` — T5 se calibra en los controles

Fecha: 2026-11-20. Revisión de `docs/spec_E2_v2_codex_artifact_tests.md` (que revisa la v1), vigente en todo lo
demás. **Sólo cambia T5.** T1–T4 y la regla de `overall` no se tocan: un T5 `fail` sigue dando `overall = fails`, y
E3 sigue negándose a correr sin `overall = survives`. Decisión del autor del 2026-11-20 (punto 1 de la auditoría
del 2026-11-18, `~/muse_sesion_20261118/auditoria/RESULTADOS.md`, T3): sustituir los placebos por ventanas de una
regla escrita, y medirlos **sobre los controles**.

## 1 · El fallo

La v1 §T5 corre E1 en el **objeto** en cuatro centros fijos (6200, 6400, 6700, 7100 Å) y falla si alguno da
`global_empirical_fap < 0.01`. Dos problemas:

1. **No podía fallar.** La FAP empírica con 33 controles no baja de 1/34 = 0.029, por encima del criterio de 0.01.
   Es el mismo suelo que llevó a E1 a la FAP paramétrica (`docs/2026-09-03_e3_cola_parametrica.md`); T5 nunca se
   cambió con E1.
2. **Los centros no son ventanas sin línea.** 6200 Å cae sobre las cabezas de TiO de una enana M: en ROXs 42B b da
   z = 3.5–5.3 en los seis métodos, con el máximo hacia 6205.7 Å. 6400 toca la de CaH 6382; 6700 está a 7 Å de
   Li I 6708; 7100 cae sobre TiO 7088.

Y el objeto no es la población adecuada para calibrar una cola: un rasgo fotosférico real en una ventana dice algo
del objeto, no de la FAP.

## 2 · Las ventanas: una regla escrita antes de calcular

`musepipe/placebo_windows.py`, copia de la regla que la auditoría escribió el 2026-11-18 **antes** de calcular la
nula contada y la rejilla (`~/muse_sesion_20261118/auditoria/T3_exceso/REGLA.md`):

1. Centros de 6100 a 7575 Å cada 25 Å (6100 = 50 Å después del hueco del láser de la AO, 5780–6050 Å). La ventana
   de cada centro es la de E1 (±500 km/s ≈ ±12 Å): de 25 en 25 no se solapan.
2. Fuera de las líneas del catálogo de G2 (`default_accretion_lines`) y de [N II] 6548/6583 y Li I 6708:
   |c0 − línea| ≥ 12 + 15 Å.
3. Fuera de **todas** las bandas de `telluric_lines.TELLURIC_BANDS`, ampliadas 15 Å por lado (la ventana c0 ± 12 no
   las toca). El código toma la lista entera, así que también la banda A del O₂, que el primer análisis de la
   auditoría había olvidado (excluye 7575).
4. Fuera de las cabezas de banda de TiO (6159, 6187, 6651, 6681, 7054, 7088, 7126), CaH (6382, 6750) y VO (7334,
   7373) Å, que degradan hacia el rojo: la ventana no toca [cabeza − 15, cabeza + 40]. **La lista está escrita de
   memoria** (Kirkpatrick et al. 1991; Reid et al. 1995) **y no está verificada contra la fuente**;
   `MOLECULAR_HEADS_VERIFIED = False` viaja al QC. Verificarla puede cambiar las ventanas, y es spec nueva.

Resultado: **diez ventanas**, 6100, 6125, 6825, 7000, 7025, 7450, 7475, 7500, 7525, 7550 Å (22 sin el punto 4).
Un run puede declarar las suyas en `h02_placebo_centers_A`; si lo hace, mandan y el QC lo dice
(`centers_source`). Ya no hay defecto en el config: sin el knob, la regla.

## 3 · La prueba: los controles

Por ventana y método, E1 completo (`analyze_halpha_method` con `rest_A = c0`, mismos anchos, ventana de continuo y
pesos que E1). De cada llamada interesan los `null_maxima`: el máximo de z de cada uno de los 33 controles en esa
ventana.

- **Cada control contra los demás:** su FAP con la nula de los otros 32 y el **estimador que E1 declara**
  (`h01_fap_estimator`; con `parametric`, la Gumbel de `fit_gumbel_tail`, la misma función que usan E1 y E3).
- **La cuenta:** si la cola está bien calibrada, una fracción `h02_detection_fap` (0.01) de esas FAP cae por
  debajo de 0.01. Por método, k de N = 10 × 33 = 330.
- **El veredicto:** binomial de una cola, P(X ≥ k | N, 0.01). Un método **falla** si p < 0.01
  (`T5_BINOMIAL_ALPHA`); T5 falla si falla alguno (`failing_methods`). Los seis métodos están muy correlacionados,
  así que la tasa de falso fallo de T5 entero está entre 1 % y 6 %; no se corrige por multiplicidad (decisión
  abierta del autor).
- **Con el estimador empírico la prueba no puede fallar** (el suelo 1/33 > 0.01), y T5 dice `unavailable` con
  `reason = empirical_estimator_floor_above_detection_fap`, no un `pass` que no prueba nada. Una ventana con menos
  de 9 controles finitos no cuenta.

## 4 · El objeto: diagnóstico que no bloquea

El objeto en las mismas ventanas se publica en `t5.rows` (con `global_empirical_fap` y `global_parametric_fap`), y
`any_above_threshold` / `placebo_max_fap_global` / `object_diagnostic_status` usan la FAP del estimador declarado.
Si cruza, va a `open_issues` como diagnóstico (lo habitual es la fotosfera); **no** cambia `t5.status`.

## 5 · QC

`t5`: `status` (el de los controles), `reason`, `design`, `centers_A`, `centers_source`, `rule` (la regla entera,
con `molecular_heads_verified`), `fap_estimator`, `detection_fap`, `binomial_alpha`, `controls` (`status`,
`failing_methods`, `by_method` con `n_trials`, `n_below`, `fraction_below`, `expected_fraction`, `binomial_p` y por
ventana `n_controls`, `n_below`, `min_fap`), y del objeto `object_diagnostic_status`, `placebo_max_fap_global`,
`any_above_threshold`, `rows`. La figura `stage_h02_t5_placebos.png` pasa a ser la fracción de controles bajo el
criterio por método, contra el 1 %.

## 6 · Efecto medido (2026-11-20, sin escribir, sobre los productos de D2 de los runs del paper)

| | aperture | optimal_ls | optimal_psfsub | psffit | sgf | lpm |
|---|---|---|---|---|---|---|
| `ROXs42Bb_sinbanda_20261111` | 0/330 | 3/330 | 2/330 | 1/330 | 1/330 | 1/330 |
| `ROXs12b_sin270_20261115` | 1/330 | 1/330 | 2/330 | 0/330 | 0/330 | 2/330 |

0–0.9 % contra el 1 % esperado: T5 pasa en los dos y E3 no se bloquea. El objeto cruza en 7550 Å (42B b, psffit) y
en 7025, 7500 y 7550 Å (12 b, varios métodos): la fotosfera de 12 b, como en la rejilla de la auditoría
(`t3_analiza.txt`). Coste: ~70 s por run (los residuos de los controles se calculan una vez por método y se pasan
a `analyze_halpha_method` como `control_residuals`).

## 7 · Verificaciones

`tests/test_h02_t5_controles.py`: una nula de máximos gaussianos pasa; dos controles contaminados por ventana
fallan con p < 0.01; con el estimador empírico, `unavailable`; la regla da las diez ventanas y explica por qué salen
los cuatro centros viejos; un rasgo fuerte del objeto en una ventana permitida no hace fallar T5. Los tests de la
v1/v2 (`test_h02_t5_calibration.py`, `test_h02_stage.py`) pasan sin cambios.
