"""C2 por exposición (`x01_extraction = "per_exposure"`): Aperture en cada cubo individual y combinación de las MEDIDAS.

Cambio 1 del plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3 y § 3.1). El modo de
siempre (`combined_cube`, el que se usa si el run no dice nada) extrae una vez del cubo combinado; este extrae el
compañero y sus controles en cada exposición, con la corrección de apertura del modelo de PSF de ESA exposición, y
combina las medidas con pesos declarados. Escribe los MISMOS productos que C2 (`spec_aperture_object.fits`, su alias
`_box3`, `_box5`, `spec_aperture_controls.npz` y `spec_aperture_qc.json`), para que D2 en adelante no cambie.

Lo que reproduce, y cómo (el test nuevo lo comprueba contra los prototipos):

* **La medida** es la del ensayo de la re-corrida (`~/muse_noche_20261217_ensayo/respuesta.py`, `mide`), que es la de
  C7 en un sello: caja de la apertura y anillo `x01_annulus_bkg_px` (8–14 px; la primaria fuera en 30 px) alrededor de
  la posición, `aperture_correction_from_psf` con el modelo de la exposición (`psf_model_mixture.json` de C1) y la
  convención de flujo del run. Los controles son las posiciones de C2 (las mismas 33) **con la fase de píxel del
  compañero**, como en el ensayo: el anillo de cada control se centra donde caería el compañero en ese píxel.
* **La combinación** es la media pesada por elemento del ensayo (`arma.py`, `combina`): en cada canal, los pesos de
  las exposiciones con valor finito, renormalizados.
* **Los pesos** (`x01_perexp_weight_law`): `plan` (los del plan del cubo combinado; en ROXs 42B b, el tiempo),
  `explicit` (`x01_perexp_weights`, por `exposure_id`) o `filter_band`: 1/σ² del filtro adaptado de E1 sobre los
  controles de cada exposición, con σ² la varianza entre controles promediada sobre centros cada
  `x01_perexp_filter_step_A` en `x01_perexp_filter_bands_A` (la banda vecina de Hα, decisión 9 del 18-12;
  `~/muse_sesion_20261218/pesos_partidos/mide.py`). El filtro necesita el eje λ, el error y los canales buenos de un
  espectro de D2 (`x01_perexp_filter_reference`): D2 corre después de C2, así que se declara uno existente y su sha
  va al QC.
* **El error** es empírico: la dispersión robusta de los controles combinados con los mismos pesos. `STAT` no se usa
  (`docs/noise_model.md`).

* **La respuesta R(λ)** (cambio 3, `x01_perexp_response = true`; la ciencia está en `musepipe/response.py`): una
  fuente falsa que es la primaria de cada exposición ⊗ su borrón (`musepipe/blur.py`, cambio 2), con el brillo del
  compañero (`x01_perexp_response_source_spectrum`, un espectro de PSF fitting existente: C4 corre después), puesta
  en los controles con la fase del compañero y medida igual que él (`measure_response`). Combinada con los mismos
  pesos, R es la mediana de los controles; el compañero y los controles calibrados se dividen por ella, y la σ
  empírica sale de los divididos. Los arrays van a `spec_aperture_response.npz`; el QC lo declara en
  `extraction.response_division`. Sin el knob, el producto es el del cambio 1, al bit.

Lo que NO hace todavía: la E4 nueva (cambio 5). Mientras tanto `x01_extraction_inputs`, que es lo que la E4 de
siempre usa para extraer sus inyecciones «igual que C2», se niega en este modo: extraería del cubo combinado y
mediría el rendimiento de otro espectro.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits

from ..apertures import same_radius_control_positions
from ..extraction.aperture import (
    ApertureExtraction,
    annulus_background_spectrum,
    aperture_correction_from_psf,
    aperture_label,
    aperture_spectrum,
    channel_flags,
    default_apertures,
)
from ..extraction.product import FORMAT_VERSION, SpectrumProduct
from ..growth_curve import resolve_flux_convention
from ..io import read_json
from ..qc.cube_qc import sha256_file
from ..stats import robust_sigma_axis0

EXTRACTION_MODES = ("combined_cube", "per_exposure")
WEIGHT_LAWS = ("plan", "explicit", "filter_band")

#: La banda vecina de Hα de la decisión 9 (18-12): centros cada 12 Å en 6330–6530 y 6600–6780 Å, los extremos
#: incluidos (33 centros). Es lo que dio H = 1745.4 en `pesos_partidos`.
DEFAULT_FILTER_BANDS_A = ((6330.0, 6530.0), (6600.0, 6780.0))
DEFAULT_FILTER_STEP_A = 12.0
#: Los canales sobre los que E1 quita el continuo y filtra: 440 canales desde 6290 Å en la rejilla de MUSE
#: (6290.8–6839.5 Å), como `pesos_ha.py` y `pesos_partidos/mide.py`.
DEFAULT_FILTER_WINDOW_A = (6290.0, 6840.0)
#: Medio lado del sello en el que se mide (el del ensayo). Se agranda solo si el anillo no cabe.
STAMP_HALF_PX = 22
DEFAULT_MAX_WORKERS = 4
#: Diferencia máxima entre el eje λ de una exposición y el de la cadena (el ensayo usó 0.01 Å; son redondeos de
#: float32, ≤ 0.002 Å medido), y entre el de la cadena y el del espectro de referencia del filtro (D2 corrige λ
#: hasta 0.08 Å; `pesos_partidos` usó 0.1 Å).
MAX_DWAVE_EXPOSURE_A = 0.01
MAX_DWAVE_REFERENCE_A = 0.1
#: El producto con la respuesta (cambio 3), junto a los de C2.
RESPONSE_PRODUCT = "spec_aperture_response.npz"


class PerExposureExtractionError(RuntimeError):
    """El modo por exposición de C2 no se puede hacer con lo que hay o con lo que se le pide."""


def extraction_mode(cfg) -> str:
    """`combined_cube` (lo de siempre) o `per_exposure`. Un valor desconocido es un error, no el modo de siempre."""

    mode = str(cfg.get("x01_extraction") or "combined_cube").strip().lower()
    if mode not in EXTRACTION_MODES:
        raise PerExposureExtractionError(f"`x01_extraction` solo entiende {EXTRACTION_MODES}, no {mode!r}.")
    return mode


@dataclass(frozen=True)
class PerExposureGeometry:
    """Dónde se mide, en los dos marcos: el de la cadena (B1) y la ventana del plan del combinado."""

    offset_yx: tuple[int, int]
    companion_chain_yx: tuple[float, float]
    primary_chain_yx: tuple[float, float]
    companion_window_yx: tuple[float, float]
    primary_window_yx: tuple[float, float]
    phase_yx: tuple[float, float]
    controls_chain_yx: dict
    controls_window_yx: dict
    chain_shape_yx: tuple[int, int]


# ------------------------------------------------------------------ geometría
def chain_window_offset(stage01_qc, chain_shape_yx, crop_npix):
    """El desplazamiento entero del marco de la cadena (B1) a la ventana del plan del combinado.

    Sale del recorte que B1 DECLARA (`crop_bounds_per_cube`), no se recalcula, y tiene que coincidir con el
    desplazamiento de centro a centro con el que C1 y C7 llevan las posiciones a cada exposición
    (`stage_e01_perobs._positions_in_window`); si no coinciden, los modelos de PSF y las medidas no están en el
    mismo sitio y esto para.
    """

    bounds = (stage01_qc or {}).get("crop_bounds_per_cube") or []
    shifts = (stage01_qc or {}).get("spatial_shifts") or []
    if len(bounds) != 1:
        raise PerExposureExtractionError(
            f"B1 declara {len(bounds)} recortes: el marco de la cadena no es una ventana del combinado.")
    if shifts and any(abs(float(shifts[0].get(k, 0.0))) > 1e-9 for k in ("shift_y", "shift_x")):
        raise PerExposureExtractionError("B1 desplazó el cubo al recortarlo: el marco de la cadena no es una ventana.")
    row = bounds[0]
    y1, y2, x1, x2 = (int(row[k]) for k in ("y1", "y2", "x1", "x2"))
    ny, nx = (int(v) for v in chain_shape_yx)
    if (y2 - y1, x2 - x1) != (ny, nx):
        raise PerExposureExtractionError(
            f"el recorte de B1 mide {(y2 - y1, x2 - x1)} y el cubo de la cadena {(ny, nx)}.")
    npix = int(crop_npix)
    centro = (npix // 2 - ny // 2, npix // 2 - nx // 2)
    if (y1, x1) != centro:
        raise PerExposureExtractionError(
            f"B1 recortó desde {(y1, x1)} y C1/C7 llevan las posiciones de centro a centro ({centro}): "
            "los modelos de PSF por exposición y la medida no estarían en el mismo sitio.")
    return y1, x1


def control_positions(object_yx, star_yx, ny, nx, aperture, *, n_controls, exclude_angle_deg):
    """Las posiciones de control de C2 para una apertura, con el MISMO margen que `control_aperture_spectra`."""

    if str(aperture.get("kind", "box")) == "box":
        margin = int(aperture.get("size", 3)) // 2 + 1
    else:
        margin = int(math.ceil(float(aperture.get("radius_px", 3.0)))) + 1
    return same_radius_control_positions(object_yx, star_yx, int(ny), int(nx), n_positions=int(n_controls),
                                         exclude_angle_deg=float(exclude_angle_deg), margin_px=int(margin))


# ------------------------------------------------------------------ medida
def _measure_at(cube, entero_yx, phase, star, apertura, r_in, r_out, excl, half, add=None):
    """Caja − anillo × npix_eff en el sello de ``entero_yx`` (con la fase ``phase``), recortado en el borde.

    ``add(y0, y1, x0, x1)``, si se da, devuelve lo que se suma al sello antes de medir (la fuente de la respuesta).
    Devuelve la medida y npix_eff.
    """

    _nz, ny, nx = cube.shape
    y, x = int(entero_yx[0]), int(entero_yx[1])
    y0, y1, x0, x1 = max(0, y - half), min(ny, y + half + 1), max(0, x - half), min(nx, x + half + 1)
    sello = np.asarray(cube[:, y0:y1, x0:x1], dtype=np.float64)
    if add is not None:
        sello = sello + add(y0, y1, x0, x1)
    q = (y - y0 + phase[0], x - x0 + phase[1])
    fondo = annulus_background_spectrum(sello, q, float(r_in), float(r_out),
                                        exclude_yx=(star[0] - y0, star[1] - x0), exclude_radius=float(excl))
    flujo, npix_eff = aperture_spectrum(sello, q, apertura)
    return np.asarray(flujo - fondo * npix_eff, dtype=np.float64), np.asarray(npix_eff, dtype=np.float64)


def measure_exposure(cube, wave, model_doc, *, companion_yx, star_yx, controls_yx, apertures, annulus_bkg_px,
                     aperture_correction="auto", growth_curve=None, stamp_half_px=STAMP_HALF_PX):
    """El compañero y sus controles en UNA exposición, en su ventana, con SU modelo de PSF.

    `companion_yx` y `star_yx` van en la ventana de la exposición; `controls_yx` es `{etiqueta: [(y, x) enteros]}`.
    Cada medida es caja − anillo × npix_eff en un sello de `2·stamp_half_px + 1` px (recortado en el borde, como
    las máscaras de C2: da lo mismo que medir en el cuadro entero). El compañero y los controles se miden con la
    fase de píxel del compañero. Devuelve `{etiqueta: {...}}` con las medidas SIN la corrección de apertura
    (`obj_raw`, `ctrl_raw`), la corrección (`apcorr`, `apcorr_mode`, `norm_radius_px`) y `npix_eff`.
    """

    cube = np.asarray(cube)
    nz = cube.shape[0]
    r_in, r_out, excl = (list(annulus_bkg_px) + [30.0])[:3]
    half = max(int(stamp_half_px), int(math.ceil(float(r_out))) + 2)
    comp = np.asarray(companion_yx, dtype=np.float64)
    phase = comp - np.round(comp)
    star = np.asarray(star_yx, dtype=np.float64)

    def una(entero_yx, apertura):
        return _measure_at(cube, entero_yx, phase, star, apertura, r_in, r_out, excl, half)

    entero = (int(round(float(comp[0]))), int(round(float(comp[1]))))
    out = {}
    for apertura in apertures:
        etiqueta = aperture_label(apertura)
        apcorr, modo, radio = aperture_correction_from_psf(wave, apertura, model_doc, center_yx=tuple(comp),
                                                           correction_mode=aperture_correction,
                                                           growth_curve=growth_curve)
        obj, npix_eff = una(entero, apertura)
        ctrl = [una(c, apertura)[0] for c in controls_yx[etiqueta]]
        out[etiqueta] = {
            "obj_raw": obj,
            "ctrl_raw": np.asarray(ctrl, dtype=np.float64).reshape(len(ctrl), nz),
            "npix_eff": npix_eff,
            "apcorr": np.asarray(apcorr, dtype=np.float64),
            "apcorr_mode": str(modo),
            "norm_radius_px": float(radio),
        }
    return out


def measure_response(cube, wave, model_doc, baseline, *, source, source_di_yx, amplitude, valid, companion_yx,
                     star_yx, controls_yx, apertures, annulus_bkg_px, aperture_correction="auto",
                     stamp_half_px=STAMP_HALF_PX):
    """La respuesta de UNA exposición en cada control (cambio 3; ``musepipe/response.py``).

    ``source`` es la fuente de brillo 1 de esa exposición (``response.source_images``), cuyo centro está en
    ``h + fase − source_di_yx`` de su recorte; se suma ``amplitude`` (S) × la fuente con su centro en control + fase del
    compañero, y se mide como en ``measure_exposure``. ``baseline`` es lo que ``measure_exposure`` dio para la misma
    exposición (la medida sin la fuente, ``ctrl_raw``). Por apertura devuelve ``by_control`` [n_controles, nz]:

        R = (con − sin) · apcorr^normrad / S     (NaN donde la norma del combinado no vale)

    y ``apcorr_normrad``, la corrección de apertura de esa exposición sin la curva de crecimiento: la fuente va en la
    convención del radio de normalización, sea cual sea la del flujo del run.
    """

    valid = np.asarray(valid, dtype=bool)
    S = np.asarray(amplitude, dtype=np.float64)
    con = measure_with_source(cube, wave, model_doc, source=source, source_di_yx=source_di_yx, amplitude=S,
                              companion_yx=companion_yx, star_yx=star_yx, controls_yx=controls_yx,
                              apertures=apertures, annulus_bkg_px=annulus_bkg_px,
                              aperture_correction=aperture_correction, stamp_half_px=stamp_half_px)
    out = {}
    for apertura in apertures:
        etiqueta = aperture_label(apertura)
        a25 = con[etiqueta]["apcorr_normrad"]
        f0 = np.asarray(baseline[etiqueta]["ctrl_raw"], dtype=np.float64)
        f1 = con[etiqueta]["with_source"].reshape(f0.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(valid[None, :], (f1 - f0) * a25 / S, np.nan)
        out[etiqueta] = {"by_control": r, "apcorr_normrad": a25}
    return out


def measure_with_source(cube, wave, model_doc, *, source, source_di_yx, amplitude, companion_yx, star_yx,
                        controls_yx, apertures, annulus_bkg_px, aperture_correction="auto",
                        stamp_half_px=STAMP_HALF_PX):
    """Los controles de UNA exposición medidos con ``amplitude`` × la fuente sumada en cada uno.

    La fuente (``response.source_images``) se pone con su centro en control + fase del compañero, como en
    ``measure_response``; ``amplitude`` es por canal (el brillo S del compañero para R, una línea para la E4 con la
    fuente de R, cambio 5). Por apertura devuelve ``with_source`` [n_controles, nz], la medida SIN corrección de
    apertura, y ``apcorr_normrad``, la corrección de esa exposición sin la curva de crecimiento.
    """

    cube = np.asarray(cube)
    nz = cube.shape[0]
    r_in, r_out, excl = (list(annulus_bkg_px) + [30.0])[:3]
    half = max(int(stamp_half_px), int(math.ceil(float(r_out))) + 2)
    comp = np.asarray(companion_yx, dtype=np.float64)
    phase = comp - np.round(comp)
    star = np.asarray(star_yx, dtype=np.float64)
    src = np.asarray(source, dtype=np.float64)
    if src.ndim != 3 or src.shape[0] != nz or src.shape[1] != src.shape[2]:
        raise PerExposureExtractionError(f"la fuente tiene forma {src.shape}; se esperaba [{nz}, n, n].")
    hs = (src.shape[1] - 1) // 2
    di = np.asarray(source_di_yx, dtype=int)
    S = np.asarray(amplitude, dtype=np.float64)

    def suma_en(c):
        # El origen del recorte de la fuente cae, en la ventana, en c − h + di: su centro, en c + fase.
        oy, ox = int(c[0]) - hs + int(di[0]), int(c[1]) - hs + int(di[1])

        def add(y0, y1, x0, x1):
            parche = np.zeros((nz, y1 - y0, x1 - x0), dtype=np.float64)
            a0, a1 = max(y0, oy), min(y1, oy + src.shape[1])
            b0, b1 = max(x0, ox), min(x1, ox + src.shape[2])
            if a1 > a0 and b1 > b0:
                parche[:, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = (
                    S[:, None, None] * src[:, a0 - oy:a1 - oy, b0 - ox:b1 - ox])
            return parche

        return add

    out = {}
    for apertura in apertures:
        etiqueta = aperture_label(apertura)
        a25, _modo, _radio = aperture_correction_from_psf(wave, apertura, model_doc, center_yx=tuple(comp),
                                                          correction_mode=aperture_correction)
        f1 = np.asarray([_measure_at(cube, c, phase, star, apertura, r_in, r_out, excl, half, add=suma_en(c))[0]
                         for c in controls_yx[etiqueta]], dtype=np.float64).reshape(len(controls_yx[etiqueta]), nz)
        out[etiqueta] = {"with_source": f1, "apcorr_normrad": np.asarray(a25, dtype=np.float64)}
    return out


# ------------------------------------------------------------------ combinación y pesos
def combine_weighted(stack, weights):
    """Media pesada por elemento sobre el eje 0, ignorando lo no finito (`arma.py`, `combina`, del ensayo).

    En cada elemento los pesos de las exposiciones con valor finito se renormalizan; sin ninguna, NaN.
    """

    x = np.asarray(stack, dtype=np.float64)
    p = np.asarray(weights, dtype=np.float64)
    if p.ndim != 1 or p.size != x.shape[0]:
        raise PerExposureExtractionError(f"{p.size} pesos para {x.shape[0]} exposiciones.")
    if np.any(~np.isfinite(p)) or np.any(p < 0) or not np.sum(p) > 0:
        raise PerExposureExtractionError("los pesos tienen que ser finitos, no negativos y sumar algo.")
    g = np.isfinite(x)
    q = p.reshape((-1,) + (1,) * (x.ndim - 1)) * g
    s = q.sum(0)
    return np.where(s > 0, (np.where(g, x, 0) * q).sum(0) / np.where(s > 0, s, 1), np.nan)


def normalise(weights):
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if not np.all(np.isfinite(w)) or np.any(w < 0) or not total > 0:
        raise PerExposureExtractionError("los pesos tienen que ser finitos, no negativos y sumar algo.")
    return w / total


def filter_centers_A(bands_A, step_A):
    """Los centros del filtro: cada `step_A` desde el principio de cada banda, el final incluido."""

    centros = []
    for lo, hi in bands_A:
        centros.extend(np.arange(float(lo), float(hi) + 1e-9, float(step_A)).tolist())
    if not centros:
        raise PerExposureExtractionError("`x01_perexp_filter_bands_A` no da ningún centro.")
    return np.asarray(centros, dtype=np.float64)


def filter_band_variances(wave_A, error, good, controls_by_exposure, centers_A, fwhm_A):
    """Por exposición, la varianza entre controles del filtro adaptado de E1, promediada sobre los centros.

    `wave_A`, `error` y `good` son los del espectro de referencia en la ventana del filtro; cada elemento de
    `controls_by_exposure` es `[n_controles, n_canales]` en esa misma ventana (con la corrección de apertura). El
    continuo se quita control por control como en E1 (`_control_residuals`) y el filtro es `matched_filter_point`:
    el de E1, no una copia.
    """

    from .stage_h01_detect import _control_residuals, matched_filter_point

    w = np.asarray(wave_A, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    g = np.asarray(good, dtype=bool)
    out = []
    for ctrl in controls_by_exposure:
        res = _control_residuals(w, np.asarray(ctrl, dtype=np.float64), g)
        amp = np.array([[matched_filter_point(w, v, e, float(c), float(fwhm_A), g)[0] for v in res]
                        for c in centers_A])
        out.append(float(np.var(amp, axis=1, ddof=1).mean()))
    return np.asarray(out, dtype=np.float64)


def load_filter_reference(path, wave_chain_A):
    """El eje λ, el error con que E1 pesa su filtro y los canales que E1 usa, de un espectro calibrado de D2.

    Canal a canal con la cadena: mismo número de canales y |Δλ| ≤ `MAX_DWAVE_REFERENCE_A` (D2 corrige λ).
    """

    from .stage_h01_detect import BAD_DETECTION_FLAGS, MATCHED_FILTER_ERROR_COLUMN

    path = Path(path)
    if not path.exists():
        raise PerExposureExtractionError(f"no existe el espectro de referencia del filtro: {path}")
    t = fits.getdata(path, "SPECTRUM")
    if MATCHED_FILTER_ERROR_COLUMN not in t.columns.names:
        raise PerExposureExtractionError(
            f"{path.name} no trae `{MATCHED_FILTER_ERROR_COLUMN}`: el filtro de E1 se pesa con esa columna de D2.")
    w0 = np.asarray(t["wave_A"], dtype=np.float64)
    e0 = np.asarray(t[MATCHED_FILTER_ERROR_COLUMN], dtype=np.float64)
    f0 = np.asarray(t["flux"], dtype=np.float64)
    fl = np.asarray(t["flags"], dtype=np.int64)
    wave_chain_A = np.asarray(wave_chain_A, dtype=np.float64)
    if w0.size != wave_chain_A.size:
        raise PerExposureExtractionError(
            f"{path.name} tiene {w0.size} canales y la cadena {wave_chain_A.size}: no hay correspondencia canal a canal.")
    dw = float(np.max(np.abs(w0 - wave_chain_A)))
    if not dw <= MAX_DWAVE_REFERENCE_A:
        raise PerExposureExtractionError(f"{path.name} se separa {dw:.3f} Å de la rejilla de la cadena.")
    good = np.isfinite(e0) & (e0 > 0) & ((fl & BAD_DETECTION_FLAGS) == 0) & np.isfinite(f0)
    return w0, e0, good, dw


def _resolve_path(value, project_root):
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else Path(project_root) / p


def _night(exposure_id):
    return str(exposure_id).split("_")[0].replace("-", "")


def _share_by_night(ids, w):
    out = {}
    for i, x in zip(ids, w):
        out[_night(i)] = out.get(_night(i), 0.0) + float(x)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ la etapa
def _exposures_to_use(obs, cfg):
    ids = [e.exposure_id for e in obs.exposures]
    repetidos = sorted({x for x in ids if ids.count(x) > 1})
    if repetidos:
        raise PerExposureExtractionError(f"`exposure_id` repetido en el plan: {repetidos}.")
    fuera = [str(x) for x in (cfg.get("x01_perexp_exclude") or [])]
    desconocidas = [x for x in fuera if x not in ids]
    if desconocidas:
        # Una errata aquí metería en silencio la exposición que se quería quitar.
        raise PerExposureExtractionError(f"`x01_perexp_exclude` nombra exposiciones que el plan no tiene: {desconocidas}.")
    usadas = [e for e in obs.exposures if e.exposure_id not in fuera]
    if len(usadas) < 1:
        raise PerExposureExtractionError("no queda ninguna exposición.")
    return usadas, fuera


def _geometry(paths, cfg, plan, chain_shape_yx):
    from .stage_x01_aperture import _load_positions

    object_yx, star_yx, positions_path, _qc = _load_positions(paths, cfg)
    qc01_path = paths["stage01_qc_json"]
    if not Path(qc01_path).exists():
        raise PerExposureExtractionError(f"falta {qc01_path}: sin el recorte de B1 no se sabe dónde cae la cadena.")
    oy, ox = chain_window_offset(read_json(qc01_path), chain_shape_yx, plan.crop_npix)
    ny, nx = chain_shape_yx
    apertures = cfg.get("x01_apertures") or default_apertures()
    ctrl_chain = {
        aperture_label(a): control_positions(object_yx, star_yx, ny, nx, a,
                                             n_controls=int(cfg.get("x01_control_apertures", 8)),
                                             exclude_angle_deg=float(cfg.get("x01_control_exclude_angle_deg", 25.0)))
        for a in apertures
    }
    comp_w = (float(object_yx[0]) + oy, float(object_yx[1]) + ox)
    star_w = (float(star_yx[0]) + oy, float(star_yx[1]) + ox)
    comp = np.asarray(comp_w)
    phase = comp - np.round(comp)
    geo = PerExposureGeometry(
        offset_yx=(oy, ox),
        companion_chain_yx=(float(object_yx[0]), float(object_yx[1])),
        primary_chain_yx=(float(star_yx[0]), float(star_yx[1])),
        companion_window_yx=comp_w,
        primary_window_yx=star_w,
        phase_yx=(float(phase[0]), float(phase[1])),
        controls_chain_yx=ctrl_chain,
        controls_window_yx={k: [(int(y) + oy, int(x) + ox) for y, x in v] for k, v in ctrl_chain.items()},
        chain_shape_yx=(int(ny), int(nx)),
    )
    return geo, positions_path


def _weights(cfg, law, usadas, medidas, etiqueta_peso, wave_chain, qc00, open_issues):
    """Los pesos normalizados de las exposiciones usadas y lo que el QC tiene que decir de ellos."""

    ids = [e.exposure_id for e in usadas]
    info = {"law": law}
    if law == "plan":
        w = normalise([float(e.weight) for e in usadas])
        info["source"] = "el `weight` de cada exposición en el plan del cubo combinado"
    elif law == "explicit":
        dados = {str(k): float(v) for k, v in (cfg.get("x01_perexp_weights") or {}).items()}
        faltan, sobran = [i for i in ids if i not in dados], [k for k in dados if k not in ids]
        if faltan or sobran:
            raise PerExposureExtractionError(
                f"`x01_perexp_weights` tiene que nombrar exactamente las exposiciones usadas: faltan {faltan}, "
                f"sobran {sobran}.")
        w = normalise([dados[i] for i in ids])
        info["source"] = "`x01_perexp_weights` del config"
    elif law == "filter_band":
        from ..spectral import resolve_lsf_fwhm_A

        ref_cfg = cfg.get("x01_perexp_filter_reference")
        if not ref_cfg:
            raise PerExposureExtractionError(
                "la ley `filter_band` necesita `x01_perexp_filter_reference`: un espectro calibrado de D2 que dé el "
                "eje λ, el error y los canales con que E1 pesa su filtro (D2 corre después de C2).")
        ref = _resolve_path(ref_cfg, cfg.get("project_root") or ".")
        w0, e0, good, dw = load_filter_reference(ref, wave_chain)
        fwhm, fwhm_src = resolve_lsf_fwhm_A(qc00, cfg, stage_key="x01_perexp_filter_fwhm_A")
        bands = [[float(a), float(b)] for a, b in (cfg.get("x01_perexp_filter_bands_A") or DEFAULT_FILTER_BANDS_A)]
        step = float(cfg.get("x01_perexp_filter_step_A", DEFAULT_FILTER_STEP_A))
        lo, hi = (float(v) for v in (cfg.get("x01_perexp_filter_window_A") or DEFAULT_FILTER_WINDOW_A))
        ventana = np.flatnonzero((np.asarray(wave_chain) >= lo) & (np.asarray(wave_chain) <= hi))
        if ventana.size < 2:
            raise PerExposureExtractionError(f"`x01_perexp_filter_window_A` = {[lo, hi]} no selecciona canales.")
        k = slice(int(ventana[0]), int(ventana[-1]) + 1)
        centros = filter_centers_A(bands, step)
        ctrls = [medidas[e.exposure_id][etiqueta_peso]["ctrl_raw"][:, k]
                 * medidas[e.exposure_id][etiqueta_peso]["apcorr"][None, k] for e in usadas]
        var = filter_band_variances(w0[k], e0[k], good[k], ctrls, centros, fwhm)
        if not np.all(np.isfinite(var)) or np.any(var <= 0):
            raise PerExposureExtractionError("la varianza del filtro no es finita y positiva en alguna exposición.")
        w = normalise(1.0 / var)
        info.update({
            "source": "1/varianza entre controles del filtro adaptado de E1, promediada sobre los centros",
            "aperture": etiqueta_peso,
            "reference": str(ref),
            "reference_sha256": sha256_file(ref),
            "reference_max_abs_dwave_A": dw,
            "fwhm_A": float(fwhm),
            "fwhm_from": fwhm_src,
            "bands_A": bands,
            "step_A": step,
            "centers_A": [float(c) for c in centros],
            "window_A": [lo, hi],
            "window_channels": [int(ventana[0]), int(ventana[-1])],
            "variance_by_exposure": {i: float(v) for i, v in zip(ids, var)},
        })
    else:
        raise PerExposureExtractionError(f"`x01_perexp_weight_law` solo entiende {WEIGHT_LAWS}, no {law!r}.")
    plan_w = normalise([float(e.weight) for e in usadas])
    info.update({
        "weights": {i: float(x) for i, x in zip(ids, w)},
        "n_eff": float(1.0 / np.sum(w ** 2)),
        "share_by_night": _share_by_night(ids, w),
        "plan_weights": {i: float(x) for i, x in zip(ids, plan_w)},
        "plan_share_by_night": _share_by_night(ids, plan_w),
    })
    return w, info


# ------------------------------------------------------------------ la respuesta (cambio 3)
def response_enabled(cfg) -> bool:
    """``x01_perexp_response``: ``true`` divide el compañero y los controles por R(λ); sin la clave, no."""

    v = cfg.get("x01_perexp_response")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise PerExposureExtractionError(f"`x01_perexp_response` es true o false, no {v!r}.")
    return v


def response_center_method(cfg) -> str:
    """``x01_perexp_response_center``: ``"centroid"`` (sin la clave) o ``"companion_fit"`` (cambio 18)."""

    from .. import response as RS

    v = cfg.get("x01_perexp_response_center")
    if v is None:
        return "centroid"
    if v not in RS.CENTER_METHODS:
        raise PerExposureExtractionError(
            f"`x01_perexp_response_center` es {' o '.join(map(repr, RS.CENTER_METHODS))}, no {v!r}.")
    return str(v)


def _companion_fit_settings(positions_qc, psf_path):
    """Cómo ajustó C1p al compañero (banda, sello, fondo), para ajustar igual a la primaria.

    Para si la posición del compañero no es la de C1p, o si C1p usó otro modelo de PSF que el de hoy: el centro de la
    estrella y la posición del compañero no saldrían del mismo ajuste, que es lo que este modo promete.
    """

    ref = (positions_qc or {}).get("position_refinement")
    if not isinstance(ref, dict):
        raise PerExposureExtractionError(
            "`x01_perexp_response_center` = 'companion_fit' necesita la posición de C1p "
            "(`companion_position_from` = 'psf'): la del documento leído no sale de un ajuste de PSF.")
    sha = (ref.get("inputs") or {}).get("psf_model_sha256")
    if sha != sha256_file(psf_path):
        raise PerExposureExtractionError(
            f"C1p ajustó al compañero con otro `psf_model.json` que el de hoy ({psf_path}): corre C1p otra vez.")
    return {"band_A": [float(v) for v in ref["image"]["band_A"]],
            "stamp_half_size": int(ref["fit"]["stamp_half_size_px"]),
            "background": str(ref["fit"]["background"])}


@dataclass(frozen=True)
class ResponsePreparation:
    """Lo que la respuesta necesita antes de recorrer las exposiciones (``prepare_response``)."""

    amplitude: np.ndarray            # S(λ), el brillo del compañero
    cleaning: object                 # response.StampCleaning
    center_int_chain_yx: tuple       # píxel entero de la primaria en el marco de la cadena
    star_in_stamp_yx: np.ndarray     # la primaria de B3 dentro del recorte
    reference: object                # response.PrimaryReference (el combinado)
    kernels: object                  # blur.BlurKernels
    angle: float
    fr: np.ndarray
    di: np.ndarray
    qc: dict


def _blur_row_qc(fila):
    keys = ("ok", "sigma_r_px", "sigma_t_px", "fwhm_px", "chi2_nu", "reason")
    out = {"exposure_id": str(fila["exposure_id"])}
    for k in keys:
        if k in fila:
            v = fila[k]
            out[k] = bool(v) if k == "ok" else (str(v) if k == "reason" else float(v))
    return out


def prepare_response(cfg, paths, plan, geo, exposures, positions_qc, wave_chain, *, max_workers=1):
    """S(λ), la limpieza del recorte, la primaria del combinado y el borrón de cada exposición usada.

    El borrón se mide con ``blur.measure_blur`` en ``x01_perexp_blur_band_A`` y se elige con ``blur.choose_kernels``
    (umbral ``x01_perexp_blur_fwhm_max_px``) sobre las exposiciones que entran: una excluida no pesa en la mediana de
    su noche.
    """

    from .. import blur as B
    from .. import response as RS
    from ..io import read_wavelength_axis
    from .stage_e01_psf import binary_offset_px

    centro = response_center_method(cfg)
    stage_dir = paths["paths"].stage_dir
    ref_cfg = cfg.get("x01_perexp_response_source_spectrum")
    if not ref_cfg:
        raise PerExposureExtractionError(
            "`x01_perexp_response` necesita `x01_perexp_response_source_spectrum`: un espectro de PSF fitting "
            "(`spec_psffit_object.fits`) que dé el brillo del compañero; C4 corre después de C2, así que se declara uno "
            "existente y su sha va al QC.")
    S, s_info = RS.source_spectrum(_resolve_path(ref_cfg, cfg.get("project_root") or "."), wave_chain,
                                   max_dwave_A=MAX_DWAVE_EXPOSURE_A)

    csv_binaria = stage_dir / "stage_e01_psfao_params.csv"
    off = binary_offset_px(cfg, positions_qc)
    campo = RS.field_source_offset(positions_qc)
    if off is not None:
        if not csv_binaria.exists():
            raise PerExposureExtractionError(f"el run declara binaria pero falta {csv_binaria} (C1).")
        coef, rms = B.binary_ratio_line(csv_binaria)
        cleaning = RS.StampCleaning(binary_ratio_coef=tuple(float(v) for v in coef),
                                    binary_offset_yx=(float(off[0]), float(off[1])), field_offset_yx=campo)
    else:
        rms = None
        cleaning = RS.StampCleaning(field_offset_yx=campo)

    # La primaria del cubo combinado: su centroide y su norma por canal.
    star_chain = np.asarray(geo.primary_chain_yx, dtype=np.float64)
    sep = float(np.hypot(*(np.asarray(geo.companion_chain_yx, dtype=np.float64) - star_chain)))
    if sep < RS.KEEP_RADIUS_PX + RS.COMPANION_CLEARANCE_PX:
        raise PerExposureExtractionError(
            f"el compañero está a {sep:.1f} px de la primaria: dentro de los {RS.KEEP_RADIUS_PX:g} + "
            f"{RS.COMPANION_CLEARANCE_PX:g} px de la fuente, que llevaría una copia de él mismo.")
    ic = np.round(star_chain).astype(int)
    c_st = star_chain - ic + RS.STAMP_HALF_PX
    cube_path = Path(paths["stage02_cube_fits"])
    if not cube_path.exists():
        raise PerExposureExtractionError(f"falta {cube_path}: la norma de la primaria sale del cubo combinado.")
    with fits.open(cube_path, memmap=True) as h:
        data = h["CUBES"].data if "CUBES" in h else h[0].data
        if data is None:
            raise PerExposureExtractionError(f"{cube_path.name} no tiene datos.")
        if data.ndim == 4:
            if data.shape[0] != 1:
                raise PerExposureExtractionError(f"{cube_path.name}: {data.shape[0]} cubos; se esperaba uno.")
            data = data[0]
        wave_c = (np.asarray(h["WAVELENGTH"].data, dtype=np.float64) if "WAVELENGTH" in h
                  else read_wavelength_axis(h, data_shape=data.shape))
        if wave_c.size != wave_chain.size:
            raise PerExposureExtractionError(f"{cube_path.name}: {wave_c.size} canales; la cadena tiene {wave_chain.size}.")
        stamps = RS.clean_primary_stamps(data, wave_c, tuple(int(v) for v in ic), c_st, cleaning)
    dw_c = float(np.max(np.abs(wave_c - wave_chain)))
    if not dw_c <= MAX_DWAVE_EXPOSURE_A:
        raise PerExposureExtractionError(f"{cube_path.name}: su eje λ se separa {dw_c:.4f} Å del de la cadena.")
    psf_path = Path(paths["psf_model_json"])
    if not psf_path.exists():
        raise PerExposureExtractionError(f"falta {psf_path}: su `norm_radius_px` es el radio de la norma.")
    psf_doc = read_json(psf_path)
    norm_r = float(psf_doc["norm_radius_px"])
    if centro == "companion_fit":
        # Cambio 18: la primaria, en la banda y con el ajuste con que C1p midió al compañero.
        c_fit, centro_info = RS.fitted_primary_center(
            stamps, wave_c, star_chain, ic, psf_doc, bad_windows_A=cfg.get("stage01c_bad_windows_A", []),
            **_companion_fit_settings(positions_qc, psf_path))
        ref = RS.primary_reference(stamps, wave_c, star_chain, ic, norm_r, center_yx=c_fit)
        centro_qc = {"center": {"method": centro, **centro_info}}
    else:
        ref = RS.primary_reference(stamps, wave_c, star_chain, ic, norm_r)
        centro_qc = {"centroid_bands_A": [[float(a), float(b)] for a, b in RS.CENTROID_BANDS_A]}
    del stamps

    # El borrón de cada exposición (cambio 2).
    band = [float(v) for v in (cfg.get("x01_perexp_blur_band_A") or B.DEFAULT_BAND_A)]
    fwhm_max = float(cfg.get("x01_perexp_blur_fwhm_max_px", B.DEFAULT_FWHM_MAX_PX))
    binaria_banda = B.binary_for_band(cfg, positions_qc, csv_binaria, band)
    filas = B.measure_blur(plan, exposures, companion_yx=geo.companion_window_yx, primary_yx=geo.primary_window_yx,
                           band_A=band, binary=binaria_banda, max_workers=max_workers)
    kernels = B.choose_kernels(filas, [e.exposure_id for e in exposures], fwhm_max_px=fwhm_max)
    angle = B.direction_angle(np.asarray(geo.companion_chain_yx, dtype=np.float64) - star_chain)
    fr, di = RS.source_offset(geo.phase_yx, ref.frac0_yx)

    qc = {
        "division": True,
        "what": ("R(λ) = [medida con la fuente − sin ella] · apcorr_normrad / S en las posiciones de control, con la "
                 "fuente = la primaria de cada exposición ⊗ su borrón, normalizada con la primaria del combinado y "
                 "con el brillo S del compañero; combinada con los pesos del compañero y mediana de los controles"),
        "source_spectrum": s_info,
        "primary_reference": {
            "cube": str(cube_path),
            "cube_sha256": sha256_file(cube_path),
            "psf_model": str(psf_path),
            "psf_model_sha256": sha256_file(psf_path),
            "max_abs_dwave_A": dw_c,
            **centro_qc,
            **ref.as_qc(),
        },
        "companion_primary_separation_px": sep,
        "stamp": {
            "half_px": RS.STAMP_HALF_PX,
            "keep_radius_px": RS.KEEP_RADIUS_PX,
            "blur_npad": RS.BLUR_NPAD,
            "center_int_chain_yx": [int(v) for v in ic],
        },
        **cleaning.as_qc(),
        "binary_ratio_rms": rms,
        "blur": {
            "band_A": band,
            "angle_rad": float(angle),
            "binary_in_band": None if binaria_banda is None else {
                "ratio": float(binaria_banda[0]), "offset_yx_px": [float(v) for v in binaria_banda[1]]},
            "kernels": kernels.as_qc(),
            "fits": [_blur_row_qc(f) for f in filas],
        },
        "source_shift": {"fractional_yx": [float(v) for v in fr], "integer_yx": [int(v) for v in di]},
        "valid_range": [float(v) for v in RS.VALID_RESPONSE],
    }
    return ResponsePreparation(amplitude=S, cleaning=cleaning, center_int_chain_yx=(int(ic[0]), int(ic[1])),
                               star_in_stamp_yx=c_st, reference=ref, kernels=kernels, angle=float(angle), fr=fr,
                               di=di, qc=qc)


def response_for_exposure(prep, cube, wave, model_doc, baseline, exposure_id, geo, *, apertures, annulus_bkg_px,
                          aperture_correction="auto"):
    """La respuesta de una exposición ya cargada: su recorte limpio, su fuente y la medida en los controles."""

    from .. import response as RS

    oy, ox = geo.offset_yx
    centro = (prep.center_int_chain_yx[0] + int(oy), prep.center_int_chain_yx[1] + int(ox))
    stamps = RS.clean_primary_stamps(cube, wave, centro, prep.star_in_stamp_yx, prep.cleaning)
    fuente = RS.source_images(stamps, prep.kernels.kernel(exposure_id), prep.angle, prep.fr, prep.reference)
    del stamps
    return measure_response(cube, wave, model_doc, baseline, source=fuente, source_di_yx=prep.di,
                            amplitude=prep.amplitude, valid=prep.reference.valid,
                            companion_yx=geo.companion_window_yx, star_yx=geo.primary_window_yx,
                            controls_yx=geo.controls_window_yx, apertures=apertures, annulus_bkg_px=annulus_bkg_px,
                            aperture_correction=aperture_correction)


def compute_perexp_products(cfg, paths):
    """El producto de C2 en modo por exposición (`StageX01Product`, el mismo tipo que el modo de siempre)."""

    from ..observations import resolve_observation_plan
    from .stage_e01b_perobs_subtract import models_by_exposure
    from .stage_x01_aperture import (
        StageX01Product,
        _aperture_qc,
        _load_residual_cube,
        _read_optional_json,
        _wavelength_frame,
    )

    cfg = dict(cfg)
    open_issues = []
    error_mode = str(cfg.get("x01_error_mode", "auto")).lower()
    if error_mode not in ("auto", "empirical"):
        raise PerExposureExtractionError(
            f"`x01_error_mode` = {error_mode!r}: por exposición el error es la dispersión de los controles "
            "combinados; STAT con los factores de M5 del cubo combinado no vale para N exposiciones pesadas.")
    if cfg.get("x01_wings_intact_apcorr") is False:
        raise PerExposureExtractionError(
            "`x01_wings_intact_apcorr` = false: por exposición la medida es siempre cubo crudo + anillo.")
    law = str(cfg.get("x01_perexp_weight_law") or "plan").strip().lower()
    if law not in WEIGHT_LAWS:
        raise PerExposureExtractionError(f"`x01_perexp_weight_law` solo entiende {WEIGHT_LAWS}, no {law!r}.")

    # El eje λ, los canales malos y la unidad, de donde los lee el modo de siempre: así las banderas del producto
    # son las mismas que las de C2 sobre el cubo combinado.
    cube_chain, wave_chain, good_mask, bad_mask, _chain_path, bunit = _load_residual_cube(paths, cfg)
    chain_shape = cube_chain.shape[1:]
    del cube_chain
    wave_chain = np.asarray(wave_chain, dtype=np.float64)

    stage_dir = paths["paths"].stage_dir
    mixture_path = stage_dir / "psf_model_mixture.json"
    if not mixture_path.exists():
        raise PerExposureExtractionError(f"falta {mixture_path}: sin el modelo de PSF de cada exposición no hay apcorr.")
    modelos = models_by_exposure(read_json(mixture_path))
    plan_cache = stage_dir / "observation_plan.json"
    obs = resolve_observation_plan(cfg["run_id"], project_root=cfg.get("project_root"),
                                   plan_json=plan_cache if plan_cache.exists() else None)
    plan = obs.plan
    usadas, fuera = _exposures_to_use(obs, cfg)
    sin_modelo = [e.exposure_id for e in usadas if e.exposure_id not in modelos]
    if sin_modelo:
        raise PerExposureExtractionError(f"{len(sin_modelo)} exposiciones sin modelo en la mezcla: {sin_modelo[:3]}...")

    geo, positions_path = _geometry(paths, cfg, plan, chain_shape)
    apertures = list(cfg.get("x01_apertures") or default_apertures())
    etiquetas = [aperture_label(a) for a in apertures]
    for etiqueta in etiquetas:
        if len(geo.controls_chain_yx[etiqueta]) < 2:
            raise PerExposureExtractionError(
                f"{etiqueta}: {len(geo.controls_chain_yx[etiqueta])} controles; sin dos no hay σ empírica.")
    annulus = [float(v) for v in (list(cfg.get("x01_annulus_bkg_px", [8.0, 14.0, 30.0])) + [30.0])[:3]]
    growth_curve, flux_convention = resolve_flux_convention(cfg, stage_dir, knob="x01_flux_convention")
    correction = cfg.get("x01_aperture_correction", "auto")

    from .stage_e01_perobs import load_aligned_exposure

    n_jobs = max(1, int(cfg.get("x01_perexp_max_workers", DEFAULT_MAX_WORKERS)))
    prep = None
    if response_enabled(cfg):
        prep = prepare_response(cfg, paths, plan, geo, usadas, read_json(positions_path), wave_chain,
                                max_workers=n_jobs)

    def una(e):
        cube, _stat, wave = load_aligned_exposure(e, plan)
        del _stat
        wave = np.asarray(wave, dtype=np.float64)
        if wave.size != wave_chain.size:
            raise PerExposureExtractionError(f"{e.exposure_id}: {wave.size} canales; la cadena tiene {wave_chain.size}.")
        dw = float(np.max(np.abs(wave - wave_chain)))
        if not dw <= MAX_DWAVE_EXPOSURE_A:
            raise PerExposureExtractionError(f"{e.exposure_id}: su eje λ se separa {dw:.4f} Å del de la cadena.")
        out = measure_exposure(cube, wave, modelos[e.exposure_id], companion_yx=geo.companion_window_yx,
                               star_yx=geo.primary_window_yx, controls_yx=geo.controls_window_yx,
                               apertures=apertures, annulus_bkg_px=annulus, aperture_correction=correction,
                               growth_curve=growth_curve)
        resp = None
        if prep is not None:
            resp = response_for_exposure(prep, cube, wave, modelos[e.exposure_id], out, e.exposure_id, geo,
                                         apertures=apertures, annulus_bkg_px=annulus, aperture_correction=correction)
        return e.exposure_id, out, dw, resp

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        filas = list(pool.map(una, usadas))
    medidas = {i: m for i, m, _, _ in filas}
    respuestas = {i: r for i, _, _, r in filas}
    dwave = max(d for _, _, d, _ in filas)

    etiqueta_peso = "box3" if "box3" in etiquetas else etiquetas[0]
    qc00 = _read_optional_json(paths["stage00q_qc_json"])
    w, info_pesos = _weights(cfg, law, usadas, medidas, etiqueta_peso, wave_chain, qc00, open_issues)
    wframe = _wavelength_frame(cfg, qc00, open_issues)
    flags = channel_flags(wave_chain, bad_windows_A=cfg.get("x01_bad_windows_A", []),
                          skyline_windows_A=cfg.get("x01_skyline_windows_A", []),
                          interpolated_windows_A=cfg.get("x01_interpolated_windows_A", []),
                          good_mask=good_mask, bad_mask=bad_mask)
    plan_path = Path(obs.source)
    plan_sha = sha256_file(plan_path) if plan_path.exists() else ""
    bkg_mode = f"annulus_{annulus[0]:g}_{annulus[1]:g}"

    from .. import response as RS

    extractions = {}
    arrays_respuesta = {}
    resumen_respuesta = {}
    for apertura, etiqueta in zip(apertures, etiquetas):
        m = [medidas[e.exposure_id][etiqueta] for e in usadas]
        apc = np.asarray([x["apcorr"] for x in m])
        cal = combine_weighted([np.vstack([x["obj_raw"][None], x["ctrl_raw"]]) * x["apcorr"][None, :] for x in m], w)
        raw = combine_weighted([np.vstack([x["obj_raw"][None], x["ctrl_raw"]]) for x in m], w)
        apcorr = np.sum(w[:, None] * apc, axis=0)
        npix_eff = combine_weighted([x["npix_eff"] for x in m], w)
        sigma_raw = robust_sigma_axis0(cal[1:])
        sigma = sigma_raw
        if prep is not None:
            # La respuesta: combinada sobre las exposiciones con los pesos del compañero, mediana de los controles;
            # el compañero y los controles calibrados se dividen por ella, y la σ empírica sale de los divididos.
            por_control = combine_weighted([respuestas[e.exposure_id][etiqueta]["by_control"] for e in usadas], w)
            r_sin = RS.median_over_controls(por_control)
            R, rellenos = RS.sanitize_response(r_sin)
            cal = cal / R[None, :]
            sigma = robust_sigma_axis0(cal[1:])
            por_exp = np.array([RS.median_over_controls(respuestas[e.exposure_id][etiqueta]["by_control"])
                                for e in usadas])
            arrays_respuesta.update({
                f"{etiqueta}_response": R,
                f"{etiqueta}_response_unsanitized": r_sin,
                f"{etiqueta}_filled_channels": rellenos,
                f"{etiqueta}_by_control": por_control,
                f"{etiqueta}_by_exposure_median": por_exp,
            })
            # Para el QC: dispersión entre controles (desviación estándar de su mediana en 8400–8900 Å, como
            # `arma.py`) y la mediana de cada exposición en esa banda.
            k = (wave_chain >= 8400.0) & (wave_chain <= 8900.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med_control = np.nanmedian(por_control[:, k], axis=1)
                med_exp = np.nanmedian(por_exp[:, k], axis=1)
            resumen_respuesta[etiqueta] = {
                "n_filled_channels": int(rellenos.sum()),
                "median_by_band": RS.band_medians(wave_chain, R),
                "spread_between_controls_8400_8900": float(np.nanstd(med_control, ddof=1)),
                "by_exposure_median_8400_8900": {e.exposure_id: float(v) for e, v in zip(usadas, med_exp)},
            }
        modos = sorted({x["apcorr_mode"] for x in m})
        header = {
            "FORMATV": FORMAT_VERSION,
            "METHOD": "aperture",
            "RUNID": str(cfg["run_id"]),
            "SRCPOS_Y": float(geo.companion_chain_yx[0]),
            "SRCPOS_X": float(geo.companion_chain_yx[1]),
            "APERTURE": etiqueta,
            "WFRAME": str(wframe),
            # La entrada no es un cubo: son N exposiciones. Se declara el plan que las nombra, con su sha.
            "INCUBE": str(plan_path),
            "INCUBESH": plan_sha,
            "NORMRAD": float(m[0]["norm_radius_px"]),
            "BUNIT": str(bunit or ""),
            "ERRMODE": "empirical",
            "APCMODE": modos[0] if len(modos) == 1 else "+".join(modos),
            "BKGMODE": bkg_mode,
            "SCALEREF": ("empirical_total_flux" if any("empirical_total" in x for x in modos)
                         else "normrad_total_flux"),
            "EXTRMODE": "per_exposure",
            "NEXP": int(len(usadas)),
            "COMBMODE": f"perexp_{law}",
        }
        if prep is not None:
            header["RESPDIV"] = "blurred_primary"
        product = SpectrumProduct(wave_A=wave_chain, flux=cal[0], flux_err=sigma, flux_err_emp=sigma,
                                  apcorr=apcorr, npix_eff=npix_eff, flags=flags, header=header)
        product.validate()
        extractions[etiqueta] = ApertureExtraction(
            product=product,
            raw_flux=raw[0],
            raw_flux_err=sigma_raw / apcorr,
            raw_flux_err_emp=sigma_raw / apcorr,
            controls_yx=list(geo.controls_chain_yx[etiqueta]),
            control_spectra=raw[1:],
            aperture=dict(apertura),
            aperture_label=etiqueta,
            error_mode="empirical",
            apcorr_mode=header["APCMODE"],
            norm_radius_px=float(m[0]["norm_radius_px"]),
            control_spectra_cal=cal[1:],
            bkg_mode=bkg_mode,
        )

    qc = _aperture_qc(extractions, cfg, paths, positions_path, str(plan_path), "not_used_per_exposure", open_issues)
    qc["input_cube"] = str(plan_path)
    qc["extraction"] = {
        "mode": "per_exposure",
        "observation_plan": str(plan_path),
        "observation_plan_sha256": plan_sha,
        "psf_model_mixture": str(mixture_path),
        "psf_model_mixture_sha256": sha256_file(mixture_path),
        "n_exposures_in_plan": int(len(obs.exposures)),
        "excluded": list(fuera),
        "exposures": [e.exposure_id for e in usadas],
        "n_exposures": int(len(usadas)),
        "chain_to_window_offset_yx": [int(v) for v in geo.offset_yx],
        "companion_window_yx": [float(v) for v in geo.companion_window_yx],
        "primary_window_yx": [float(v) for v in geo.primary_window_yx],
        "pixel_phase_yx": [float(v) for v in geo.phase_yx],
        "controls_chain_yx": {k: [[int(y), int(x)] for y, x in v] for k, v in geo.controls_chain_yx.items()},
        "n_controls": {k: int(len(v)) for k, v in geo.controls_chain_yx.items()},
        "controls_at_companion_phase": True,
        "annulus_bkg_px": annulus,
        "aperture_correction": "por exposición, del modelo de PSF de esa exposición (psf_model_mixture.json)",
        "flux_convention": flux_convention,
        "weights": info_pesos,
        "max_abs_dwave_exposure_vs_chain_A": dwave,
        "errors": "empíricos: dispersión robusta de los controles combinados con los mismos pesos; STAT no se usa",
        "control_spectra_raw": ("en este modo, los controles combinados con el anillo restado y sin la corrección "
                                "de apertura (en el modo del cubo combinado, sin restar el anillo)"),
        "apcorr_column": "media pesada de la corrección de cada exposición; flux NO es raw_flux × apcorr",
        "response_division": "no (`x01_perexp_response` no está puesto)",
    }
    if prep is None:
        return StageX01Product(extractions=extractions, qc=qc)
    qc["extraction"]["response_division"] = {
        **prep.qc,
        "by_aperture": resumen_respuesta,
        "applied_to": ("flux, los controles calibrados (`control_spectra`) y la σ empírica, que sale de los controles "
                       "divididos; `raw_flux`, `raw_flux_err` y `control_spectra_raw` quedan sin dividir"),
        "product": RESPONSE_PRODUCT,
    }
    arrays_respuesta.update({
        "wave_A": wave_chain,
        "exposures": np.asarray([e.exposure_id for e in usadas]),
        "weights": np.asarray(w, dtype=np.float64),
        "kernels_px": np.asarray([prep.kernels.kernel(e.exposure_id) for e in usadas], dtype=np.float64),
        "source_spectrum": prep.amplitude,
        "primary_norm": prep.reference.norm,
        "primary_norm_valid": prep.reference.valid,
    })
    return StageX01Product(extractions=extractions, qc=qc, arrays=arrays_respuesta)


__all__ = [
    "DEFAULT_FILTER_BANDS_A",
    "DEFAULT_FILTER_STEP_A",
    "DEFAULT_FILTER_WINDOW_A",
    "EXTRACTION_MODES",
    "PerExposureExtractionError",
    "PerExposureGeometry",
    "WEIGHT_LAWS",
    "chain_window_offset",
    "combine_weighted",
    "compute_perexp_products",
    "control_positions",
    "extraction_mode",
    "filter_band_variances",
    "filter_centers_A",
    "load_filter_reference",
    "measure_exposure",
    "measure_response",
    "measure_with_source",
    "normalise",
    "prepare_response",
    "response_center_method",
    "response_enabled",
    "response_for_exposure",
    "RESPONSE_PRODUCT",
    "ResponsePreparation",
]
