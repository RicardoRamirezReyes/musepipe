"""Ventanas sin línea para los placebos de E2 (T5): la regla de la auditoría del 2026-11-18, con las bandas moleculares
verificadas contra las fuentes el 2026-11-22 (spec E2 v4).

La regla se escribió ANTES de calcular nada con ella (`docs/spec_E2_v3_codex_artifact_tests.md` la copia) y no se
ajustó a ninguna cifra: sale de los catálogos del pipeline. T5 tenía cuatro centros fijos (6200, 6400, 6700, 7100 Å)
y el primero cae sobre las cabezas de TiO de una enana M: en ROXs 42B b da z = 3.5-5.3 en los seis métodos.

1. Centros de 6100 a 7575 Å cada 25 Å (6100 = 50 Å después del hueco del láser de la AO; 7575 = el último antes de
   la banda A del O₂). La ventana de cada centro es la de E1, ±500 km/s ≈ ±12 Å: de 25 en 25 no se solapan.
2. Fuera de las líneas del catálogo de G2 y de [N II] 6548/6583 y Li I 6708 (que G2 no mide): |c0 − línea| ≥ 12 + 15.
3. Fuera de TODAS las bandas telúricas de `telluric_lines.TELLURIC_BANDS`, ampliadas 15 Å por lado.
4. Fuera de las bandas moleculares de las enanas M tardías (spec E2 v4). La v3 llevaba una lista de memoria que
   suponía todas las bandas degradadas al rojo; verificada contra las fuentes (Pearse & Gaydon 1941; Phillips 1969;
   Keenan & Schroeder 1952; Kirkpatrick et al. 1991, 1999; Reid et al. 1995), el TiO estaba bien, el CaH se degrada al
   VIOLETA, «CaH 6750» no era una cabeza sino el borde azul de un canal (6750-7050 Å) y el VO es un canal de ~15
   cabezas (7334-7534 Å). Ahora:
   - cada cabeza, con su sombreado: al rojo, la ventana no toca [cabeza − 15, cabeza + 40]; al violeta, el espejo,
     [cabeza − 40, cabeza + 15] (los mismos 15 y 40 de la v3, sin elegir otros);
   - los canales que las fuentes dan como intervalo, con el margen de 15 Å por lado.
   Solo entran bandas que una fuente ESTELAR ve en enanas M; las de laboratorio que ninguna ve (VO Δv=+2 y sistema
   amarillo, CaH A-X Δv=−1) no. Las longitudes de onda son en aire, como MUSE.

Con esto quedan dos ventanas (6100, 6125): en una M tardía no hay ventana sin banda entre ~6150 y 7575 Å. La
verificación, cabeza por cabeza y con sus fuentes, está en `docs/spec_E2_v4_codex_artifact_tests.md`.
"""

from __future__ import annotations

import numpy as np

from .telluric_lines import TELLURIC_BANDS

GRID_START_A = 6100.0
GRID_STOP_A = 7575.0
GRID_STEP_A = 25.0
#: media ventana de E1 (±500 km/s en el intervalo: 10.2-12.6 Å), redondeada como en la regla
HALF_WINDOW_A = 12.0
MARGIN_A = 15.0
#: cuánto se extiende una banda molecular desde su cabeza, en el sentido de su sombreado (hacia el rojo, como en la
#: v3; hacia el violeta, el mismo número)
MOLECULAR_RED_EXTENT_A = 40.0
MOLECULAR_VIOLET_EXTENT_A = MOLECULAR_RED_EXTENT_A

#: líneas que no son del catálogo de G2 pero caen en el intervalo
EXTRA_LINES_A = {"[N II] 6548": 6548.05, "[N II] 6583": 6583.45, "Li I 6708": 6707.8}

_PG41 = "Pearse & Gaydon 1941, Identification of Molecular Spectra"
_PH69 = "Phillips 1969, ApJ 157, 449, Table 5"
_KHM91 = "Kirkpatrick, Henry & McCarthy 1991, ApJS 77, 417, Table 5"
_K99 = "Kirkpatrick et al. 1999, ApJ 519, 802, Table 4"
_KS52 = "Keenan & Schroeder 1952, ApJ 115, 82, Table 1"

#: (especie, sistema y rama, cabeza en Å (aire), sombreado, fuente). Verificadas el 2026-11-22.
MOLECULAR_HEADS = (
    ("TiO", "gamma' B-X (0,0) R1", 6158.55, "red", _PH69),
    ("TiO", "gamma' B-X (0,0) R2", 6186.90, "red", _PH69),
    ("TiO", "gamma' B-X (0,0) R3", 6214.87, "red", _PH69),
    ("TiO", "gamma' B-X (1,1)", 6217.0, "red", _PH69),
    ("TiO", "gamma' B-X (1,1)", 6240.0, "red", _PH69),
    ("TiO", "gamma' B-X (1,1)", 6276.0, "red", _PH69),
    ("TiO", "gamma' B-X (2,2) R2", 6293.0, "red", _PH69),
    # KHM91 no da sistema ni sombreado (de Faÿ et al. 1974); los sistemas del TiO en este intervalo van al rojo
    ("TiO", "KHM91, sin sistema", 6322.0, "red", _KHM91),
    ("TiO", "KHM91, sin sistema", 6358.0, "red", _KHM91),
    ("TiO", "KHM91, sin sistema", 6448.0, "red", _KHM91),
    ("TiO", "KHM91, sin sistema", 6512.0, "red", _KHM91),
    ("TiO", "gamma' B-X (0,1)", 6569.0, "red", _PH69 + "; " + _KHM91),
    ("TiO", "gamma' B-X (0,1)", 6596.0, "red", _PH69 + "; " + _KHM91),
    ("TiO", "gamma' B-X (0,1)", 6629.0, "red", _PH69 + "; " + _KHM91),
    ("TiO", "gamma A-X (1,0) Ra", 6651.5, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (1,0) Rb", 6681.1, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (1,0) Rc", 6714.4, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (2,1) Ra", 6719.3, "red", _PG41 + ", p. 192"),
    ("TiO", "KHM91, sin sistema", 6746.0, "red", _KHM91),
    ("TiO", "KHM91, sin sistema", 6814.0, "red", _KHM91),
    ("TiO", "gamma A-X (4,3) Ra", 6852.3, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (0,0) Ra", 7054.5, "red", _PG41 + ", p. 192; " + _K99),
    ("TiO", "gamma A-X (0,0) Rb", 7087.9, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (0,0) Rc", 7125.6, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (1,1) Rb", 7159.0, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (1,1) Rc", 7197.7, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (1,1) Qc", 7219.4, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (2,2) Rc", 7269.0, "red", _PG41 + ", p. 192"),
    ("TiO", "gamma A-X (0,1) Ra", 7589.6, "red", _PG41 + ", p. 192; " + _K99),
    ("CaH", "B-X (0,0) P2", 6382.1, "violet", _PG41 + ", p. 91"),
    ("CaH", "B-X (0,0) P1", 6389.3, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (1,1) Q2", 6902.6, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (0,0) Q2", 6919.8, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (1,1) Q1", 6928.6, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (0,0) Q1", 6942.6, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (1,1) P2", 7005.0, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (1,1) P1", 7006.0, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (0,0) P1", 7028.0, "violet", _PG41 + ", p. 91"),
    ("CaH", "A-X (0,0) P2", 7035.0, "violet", _PG41 + ", p. 91"),
    ("VO", "B-X (1,0)", 7333.83, "red", _KS52),
    ("VO", "B-X (1,0)", 7372.45, "red", _KS52),
    ("VO", "B-X dv=+1, la última", 7534.0, "red", _KS52 + "; " + _KHM91),
)

#: (especie, sistema, desde, hasta (Å), fuente): bandas que las fuentes dan como canal, no como cabeza
MOLECULAR_TROUGHS = (
    ("CaOH", "", 6230.0, 6240.0, "Reid, Hawley & Gizis 1995, AJ 110, 1838, Table 2"),
    ("CaH", "A-X (0,0)", 6750.0, 7050.0, _K99 + " («broad trough»); " + _KHM91),
    ("VO", "B-X (1,0)", 7334.0, 7534.0, _K99 + " («broad trough»); " + _KS52),
)
MOLECULAR_HEADS_VERIFIED = True

#: la vista de la v3 (especie -> cabezas), que el QC sigue publicando
MOLECULAR_HEADS_A = {
    especie: tuple(h for e, _s, h, _d, _f in MOLECULAR_HEADS if e == especie)
    for especie in dict.fromkeys(e for e, *_ in MOLECULAR_HEADS)
}


def _molecular_interval_A(cabeza_A, sombreado):
    if sombreado == "red":
        return cabeza_A - MARGIN_A, cabeza_A + MOLECULAR_RED_EXTENT_A
    if sombreado == "violet":
        return cabeza_A - MOLECULAR_VIOLET_EXTENT_A, cabeza_A + MARGIN_A
    raise ValueError(f"sombreado desconocido: {sombreado!r}")


def molecular_reason(center_A):
    """`None` si la ventana de `center_A` no toca ninguna banda molecular; si no, la más cercana a su centro."""
    c0 = float(center_A)
    lo, hi = c0 - HALF_WINDOW_A, c0 + HALF_WINDOW_A
    tocadas = []
    for especie, _sistema, cabeza, sombreado, _fuente in MOLECULAR_HEADS:
        a, b = _molecular_interval_A(cabeza, sombreado)
        if hi >= a and lo <= b:
            tocadas.append((abs(c0 - cabeza), f"molecular:{especie} {cabeza:.0f}"))
    for especie, _sistema, desde, hasta, _fuente in MOLECULAR_TROUGHS:
        if hi >= desde - MARGIN_A and lo <= hasta + MARGIN_A:
            distancia = 0.0 if desde <= c0 <= hasta else min(abs(c0 - desde), abs(c0 - hasta))
            tocadas.append((distancia, f"molecular:{especie} {desde:.0f}-{hasta:.0f}"))
    # la más cercana; a igual distancia, la primera de la lista
    return min(tocadas, key=lambda t: t[0])[1] if tocadas else None


def _catalog_lines_A():
    from .stages.stage07_accretion_lines import default_accretion_lines

    lineas = {str(ln["name"]): float(ln["wave_A"]) for ln in default_accretion_lines()}
    lineas.update(EXTRA_LINES_A)
    return lineas


def exclusion_reason(center_A, *, molecular=True, lines_A=None):
    """`None` si el centro es una ventana sin línea; si no, qué punto de la regla lo excluye."""
    c0 = float(center_A)
    lo, hi = c0 - HALF_WINDOW_A, c0 + HALF_WINDOW_A
    lineas = _catalog_lines_A() if lines_A is None else dict(lines_A)
    for nombre, w in lineas.items():
        if abs(c0 - float(w)) < HALF_WINDOW_A + MARGIN_A:
            return f"line:{nombre}"
    for banda in TELLURIC_BANDS:
        if hi >= float(banda["lo_A"]) - MARGIN_A and lo <= float(banda["hi_A"]) + MARGIN_A:
            return f"telluric:{banda['name']}"
    if molecular:
        return molecular_reason(c0)
    return None


def placebo_centers_A(*, molecular=True, lines_A=None):
    """Los centros permitidos por la regla, en orden."""
    rejilla = np.arange(GRID_START_A, GRID_STOP_A + 0.5 * GRID_STEP_A, GRID_STEP_A)
    return [float(c) for c in rejilla if exclusion_reason(c, molecular=molecular, lines_A=lines_A) is None]


def rule_summary():
    """Lo que viaja al QC para que la regla se pueda leer sin el código."""
    return {
        "grid_A": [GRID_START_A, GRID_STOP_A, GRID_STEP_A],
        "half_window_A": HALF_WINDOW_A,
        "margin_A": MARGIN_A,
        "molecular_red_extent_A": MOLECULAR_RED_EXTENT_A,
        "molecular_violet_extent_A": MOLECULAR_VIOLET_EXTENT_A,
        "lines": "G2 default catalog + " + ", ".join(EXTRA_LINES_A),
        "telluric_bands": "telluric_lines.TELLURIC_BANDS, all severities",
        "molecular_heads_A": {k: list(v) for k, v in MOLECULAR_HEADS_A.items()},
        "molecular_heads": [
            {"species": e, "system": s, "head_A": h, "shading": d, "source": f} for e, s, h, d, f in MOLECULAR_HEADS
        ],
        "molecular_troughs": [
            {"species": e, "system": s, "from_A": a, "to_A": b, "source": f} for e, s, a, b, f in MOLECULAR_TROUGHS
        ],
        "molecular_heads_verified": MOLECULAR_HEADS_VERIFIED,
        "wavelength_scale": "air",
        "source": "audit 2026-11-18 (rule written before computing); molecular bands verified against the sources "
                  "2026-11-22; docs/spec_E2_v4_codex_artifact_tests.md",
    }


__all__ = [
    "EXTRA_LINES_A",
    "MOLECULAR_HEADS",
    "MOLECULAR_HEADS_A",
    "MOLECULAR_HEADS_VERIFIED",
    "MOLECULAR_TROUGHS",
    "exclusion_reason",
    "molecular_reason",
    "placebo_centers_A",
    "rule_summary",
]
