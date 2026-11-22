# Especificación E2 v4 · `H02_artifact_tests` — las bandas moleculares de T5, verificadas

Fecha: 2026-11-22. Revisión de `docs/spec_E2_v3_codex_artifact_tests.md`, vigente en todo lo demás. **Solo cambia el
punto 4 de la regla de las ventanas (v3 §2)**: la lista de bandas moleculares. La prueba (v3 §3), el diagnóstico del
objeto (§4), las claves del QC (§5) y T1–T4 no se tocan. La v3 lo pedía así: «Verificarla puede cambiar las ventanas,
y es spec nueva». Decisión del autor del 2026-11-22 (opción (a): la lista verificada, tal cual).

## 1 · El fallo

La v3 §2.4 excluía las ventanas que tocan [cabeza − 15, cabeza + 40] Å de TiO (6159, 6187, 6651, 6681, 7054, 7088,
7126), CaH (6382, 6750) y VO (7334, 7373), una lista **escrita de memoria** que suponía todas las bandas degradadas
al rojo (`MOLECULAR_HEADS_VERIFIED = False` en el QC). Con ella quedaban diez ventanas, y en ROXs 12 b el objeto
cruzaba en 7025 Å (los seis métodos, z 6–8) y en 7500–7550 Å (lectura de la re-corrida, 2026-11-22, punto 4).

## 2 · La verificación

Se buscaron las cabezas en las fuentes sin partir de la lista; las decisivas se releyeron sobre la página. Extractos y
tabla completa en `~/muse_sesion_20261122/bandas/` (`VERIFICACION.md`, `fuentes/`).

| lista v3 | fuente | veredicto |
|---|---|---|
| TiO 6159, 6187 | γ′ B³Π–X³Δ (0,0) R1 6158.55, R2 6186.90 (Phillips 1969, Tabla 5) | bien |
| TiO 6651, 6681 | γ A³Φ–X³Δ (1,0) Ra 6651.5, Rb 6681.1 (Pearse & Gaydon 1941, p. 192: «degraded to longer wave-lengths») | bien |
| TiO 7054, 7088, 7126 | γ (0,0) Ra 7054.5, Rb 7087.9, Rc 7125.6 (P&G p. 192; Kirkpatrick et al. 1999, Tabla 4: «7053 head, degraded to red») | bien |
| CaH 6382 | B²Σ–X²Σ P2 6382.1, P1 6389.3 (P&G p. 91) | posición bien; **se degrada al violeta** («Bands degraded to the violet») |
| CaH 6750 | no es una cabeza: borde azul del canal A²Π–X²Σ (0,0), «broad trough 6750–7050» (K99 Tabla 4; Kirkpatrick et al. 1991), con cabezas P 7005–7035 y Q 6902.6–6942.6 (P&G p. 91), al violeta | **mal** |
| VO 7334, 7373 | B⁴Π–X⁴Σ⁻ 7333.83, 7372.45 (Keenan & Schroeder 1952, Tabla 1), pero el VO es un canal, «broad trough 7334–7534» (K99 Tabla 4: «VO lacks a sharp bandhead»), con ~15 cabezas hasta 7534.0 | **incompleto** |

Faltaban: TiO γ′ (0,0) R3 6214.87, (1,1) 6217/6240/6276, (2,2) 6293, (0,1) 6569/6596/6629 (Phillips 1969); TiO γ
(1,0) Rc 6714.4, (2,1) 6719.3, (4,3) 6852.3, (1,1)/(2,2) 7159.0–7269.0, (0,1) Ra 7589.6 (P&G); TiO 6322, 6358, 6448,
6512, 6746, 6814 (Kirkpatrick et al. 1991, Tabla 5, sin sistema ni sombreado: se toman al rojo, como los sistemas del
TiO en este intervalo); CaOH 6230–6240 (Reid et al. 1995, Tabla 2).

**No entran** las bandas que solo se conocen en el laboratorio y que ninguna fuente estelar ve en enanas M: VO B–X
Δv=+2 (6957–7097) y sistema amarillo (6477–6918), CaH A–X Δv=−1 (orígenes 7484–7613). Las fuentes de laboratorio están
en aire, como MUSE (aire − vacío ≈ 2 Å, menos que los márgenes).

## 3 · La regla nueva (punto 4)

`musepipe/placebo_windows.py`: `MOLECULAR_HEADS` (especie, sistema, cabeza, sombreado, fuente) y `MOLECULAR_TROUGHS`
(especie, sistema, desde, hasta, fuente); `MOLECULAR_HEADS_VERIFIED = True`.

- Una cabeza **al rojo** excluye la ventana que toca [cabeza − 15, cabeza + 40]; una **al violeta**, el espejo,
  [cabeza − 40, cabeza + 15]. Son los 15 y 40 Å de la v3; no se eligió ningún número nuevo.
- Un **canal** excluye la ventana que toca [desde − 15, hasta + 15].
- `exclusion_reason` da, de las bandas que la ventana toca, la más cercana a su centro (0 dentro de un canal), con el
  mismo formato de la v3 (`molecular:TiO 7088`, `molecular:VO 7334-7534`). Líneas y telúricas van antes, como en la v3.

Resultado: **dos ventanas, 6100 y 6125 Å** (22 sin el punto 4, como en la v3). Salen 6825 (canal del CaH; también la
banda CaH2 de Reid, 6814–6846), 7000 y 7025 (canal y cabezas P del CaH A–X) y 7450–7550 (canal del VO; 7550, por la
cabeza 7534.0). En una enana M tardía no hay ventana sin banda molecular entre ~6150 y 7575 Å.

El QC (`t5.rule`) añade `molecular_heads` (cada cabeza con su sombreado y fuente), `molecular_troughs`,
`molecular_violet_extent_A` y `wavelength_scale`; sigue publicando `molecular_heads_A` (especie → cabezas).

## 4 · Lo que se pierde

Con dos ventanas, N = 2 × 33 = 66 por método en vez de 330. La binomial (v3 §3) falla con k ≥ 4 de 66 (6.1 %), contra
k ≥ 9 de 330 (2.7 %): la prueba de los controles detecta peor una cola mal calibrada. Se acepta (decisión del autor):
las ventanas de la v3 que se pierden no eran sin línea en el objeto. Medir el criterio molecular solo en el objeto y
los controles en las 22 ventanas (que llevan el halo de una primaria M0–M1, con TiO propio) queda como estudio aparte.

## 5 · Efecto medido (2026-11-22, sin escribir, de los QC de E2 del 2026-11-21)

Las nulas de cada ventana no dependen de las demás: las cuentas de la v4 son las de 6100 y 6125 en el QC de la v3.

| | aperture | optimal_ls | optimal_psfsub | psffit | sgf | lpm |
|---|---|---|---|---|---|---|
| `ROXs42Bb_sinbanda_20261111` | 0/66 | 1/66 | 0/66 | 0/66 | 0/66 | 0/66 |
| `ROXs12b_sin270_20261115` | 0/66 | 0/66 | 1/66 | 0/66 | 0/66 | 1/66 |

T5 pasa en los dos (p ≥ 0.49). El objeto no cruza en ninguno (FAP paramétrica mínima 0.15; z ≤ 2.9): el diagnóstico de
7025 y 7500–7550 Å en 12 b desaparece. Esa señal no era una línea: la ventana de 7025 está a 17 Å del escalón del TiO en
7054.5, y el residuo de E1 (flujo − `cont_runmed`, mediana móvil de 80 Å) queda positivo en el pseudo-continuo
7025–7052 porque la mediana ya entra en la banda (figura en `~/muse_sesion_20261122/bandas/ventanas_y_cabezas.png`). El
margen azul de 15 Å es menor que la media ventana de la mediana (40 Å); con la lista verificada no hace falta tocarlo,
y no se toca.

## 6 · Verificaciones

`tests/test_placebo_windows_bandas_verificadas.py`: la lista está verificada y cada banda trae su fuente; el CaH va al
violeta y el TiO y el VO al rojo; una cabeza al violeta excluye hacia el azul; «CaH 6750» ya no es una cabeza y el CaH
A–X y el VO son canales; las siete cabezas de TiO de la v3 siguen a menos de 0.6 Å de una verificada; la regla da 6100
y 6125 Å (y 22 sin el punto 4); 7025 sale por el CaH; el QC lleva la regla entera.

De `tests/test_h02_t5_controles.py`, dos tests fijaban la v3 y cambiaron con el «sí» del autor (2026-11-22, uno por
cambio): `test_the_rule_gives_the_ten_windows_of_the_audit` → `test_the_rule_gives_the_windows_of_spec_v4` (6100 y 6125) y
`test_a_feature_in_the_object_is_a_diagnostic_not_a_failure` (un espectro sintético de 6900–7100 Å, cuyas ventanas 7000
y 7025 ya no existen; ahora 6040–6200 Å con el rasgo en 6100). `test_why_the_old_centers_go` pasa sin cambios.
