"""Ventanas sin línea para los placebos de E2 (T5): la regla de la auditoría del 2026-11-18.

La regla se escribió ANTES de calcular nada con ella (`docs/spec_E2_v3_codex_artifact_tests.md` la copia) y no se
ajustó a ninguna cifra: sale de los catálogos del pipeline. T5 tenía cuatro centros fijos (6200, 6400, 6700, 7100 Å)
y el primero cae sobre las cabezas de TiO de una enana M: en ROXs 42B b da z = 3.5-5.3 en los seis métodos.

1. Centros de 6100 a 7575 Å cada 25 Å (6100 = 50 Å después del hueco del láser de la AO; 7575 = el último antes de
   la banda A del O₂). La ventana de cada centro es la de E1, ±500 km/s ≈ ±12 Å: de 25 en 25 no se solapan.
2. Fuera de las líneas del catálogo de G2 y de [N II] 6548/6583 y Li I 6708 (que G2 no mide): |c0 − línea| ≥ 12 + 15.
3. Fuera de TODAS las bandas telúricas de `telluric_lines.TELLURIC_BANDS`, ampliadas 15 Å por lado.
4. Fuera de las cabezas de banda moleculares de las enanas M, que degradan hacia el rojo: la ventana no toca
   [cabeza − 15, cabeza + 40]. **La lista de cabezas está escrita de memoria** de la literatura de clasificación
   (Kirkpatrick et al. 1991; Reid et al. 1995) y **no está verificada contra la fuente** (`MOLECULAR_HEADS_VERIFIED`).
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
#: cuánto se extiende una banda molecular hacia el rojo de su cabeza
MOLECULAR_RED_EXTENT_A = 40.0

#: líneas que no son del catálogo de G2 pero caen en el intervalo
EXTRA_LINES_A = {"[N II] 6548": 6548.05, "[N II] 6583": 6583.45, "Li I 6708": 6707.8}

#: cabezas de banda de TiO, CaH y VO; DE MEMORIA, sin verificar contra Kirkpatrick+1991 / Reid+1995
MOLECULAR_HEADS_A = {
    "TiO": (6159.0, 6187.0, 6651.0, 6681.0, 7054.0, 7088.0, 7126.0),
    "CaH": (6382.0, 6750.0),
    "VO": (7334.0, 7373.0),
}
MOLECULAR_HEADS_VERIFIED = False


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
        for especie, cabezas in MOLECULAR_HEADS_A.items():
            for cabeza in cabezas:
                if hi >= cabeza - MARGIN_A and lo <= cabeza + MOLECULAR_RED_EXTENT_A:
                    return f"molecular:{especie} {cabeza:.0f}"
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
        "lines": "G2 default catalog + " + ", ".join(EXTRA_LINES_A),
        "telluric_bands": "telluric_lines.TELLURIC_BANDS, all severities",
        "molecular_heads_A": {k: list(v) for k, v in MOLECULAR_HEADS_A.items()},
        "molecular_heads_verified": MOLECULAR_HEADS_VERIFIED,
        "source": "audit 2026-11-18 (rule written before computing); docs/spec_E2_v3_codex_artifact_tests.md",
    }


__all__ = [
    "EXTRA_LINES_A",
    "MOLECULAR_HEADS_A",
    "MOLECULAR_HEADS_VERIFIED",
    "exclusion_reason",
    "placebo_centers_A",
    "rule_summary",
]
