"""Qué documento de posiciones lee la cadena después de C1 (cambio 7 de la re-corrida final).

B3 (`stage01c_localize`) sitúa al compañero con una gaussiana circular, porque corre antes de C1 y C1 necesita esa
posición para enmascararlo. Con el modelo de PSF de C1 ya hecho, C1p (`stage_c1p_psf_position`) vuelve a ajustar la
posición sobre la MISMA imagen residual de B3, ahora con la PSF de MUSE, y escribe un documento con el mismo esquema
que `stage01c_qc.json` (una copia, con `companion.pos_yx` cambiado).

El knob `companion_position_from` dice cuál leen las etapas que van después de C1:

- sin la clave, o `"b3"`: `stage01c_qc.json`, como siempre (al bit);
- `"psf"`: `stage_c1p_psf_position_qc.json`; si no existe, error (nunca la de B3 en silencio).

C1 sigue leyendo la de B3 aunque el knob diga `"psf"`: C1p depende del modelo de C1, y C1 no puede depender de C1p.
Un knob de posiciones propio de una etapa (`x01_positions_qc`, `x03_positions_qc`) junto con `"psf"` es ambiguo y
para: hay que quitar uno de los dos.

Solo biblioteca estándar: lo importan etapas y notebooks.
"""

from __future__ import annotations

from pathlib import Path

B3_QC_NAME = "stage01c_qc.json"
PSF_QC_NAME = "stage_c1p_psf_position_qc.json"
KNOB = "companion_position_from"
SOURCES = ("b3", "psf")


class PositionSourceError(ValueError):
    """El knob `companion_position_from` no se puede cumplir tal como está."""


def position_source(cfg) -> str:
    """`"b3"` o `"psf"`, según `companion_position_from`; sin la clave, `"b3"`."""

    value = (cfg or {}).get(KNOB)
    if value is None:
        return "b3"
    if value not in SOURCES:
        raise PositionSourceError(f"`{KNOB}` es {' o '.join(map(repr, SOURCES))}, no {value!r}.")
    return str(value)


def positions_qc_path(b3_qc_path, cfg, *, explicit=None) -> Path:
    """El documento de posiciones que una etapa posterior a C1 tiene que leer.

    ``b3_qc_path`` es el que la etapa lee hoy (``stage01c_qc.json`` en su carpeta de stages); ``explicit``, el valor
    de su knob propio de posiciones, si lo tiene. Con ``"b3"`` se devuelve ``explicit`` o ``b3_qc_path`` tal cual;
    con ``"psf"``, el documento de C1p en la misma carpeta (idempotente: si ya se pasa ese, sale el mismo).
    """

    source = position_source(cfg)
    if explicit:
        if source == "psf":
            raise PositionSourceError(
                f"`{KNOB}` = 'psf' y además un knob de posiciones propio de la etapa ({explicit}): es ambiguo; "
                "quita uno de los dos.")
        return Path(explicit)
    path = Path(b3_qc_path)
    if source == "b3":
        return path
    psf_path = path.parent / PSF_QC_NAME
    if not psf_path.exists():
        raise FileNotFoundError(
            f"`{KNOB}` = 'psf' y falta {psf_path}: corre C1p (`python -m musepipe.stages.stage_c1p_psf_position`).")
    return psf_path


__all__ = ["B3_QC_NAME", "KNOB", "PSF_QC_NAME", "PositionSourceError", "SOURCES", "position_source", "positions_qc_path"]
