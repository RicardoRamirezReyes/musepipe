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

Lo que NO hace todavía: dividir por la respuesta R(λ) (cambio 3) ni la E4 nueva (cambio 5). Mientras tanto
`x01_extraction_inputs`, que es lo que la E4 de siempre usa para extraer sus inyecciones «igual que C2», se niega en
este modo: extraería del cubo combinado y mediría el rendimiento de otro espectro.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path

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
    nz, ny, nx = cube.shape
    r_in, r_out, excl = (list(annulus_bkg_px) + [30.0])[:3]
    half = max(int(stamp_half_px), int(math.ceil(float(r_out))) + 2)
    comp = np.asarray(companion_yx, dtype=np.float64)
    phase = comp - np.round(comp)
    star = np.asarray(star_yx, dtype=np.float64)

    def una(entero_yx, apertura):
        y, x = int(entero_yx[0]), int(entero_yx[1])
        y0, y1, x0, x1 = max(0, y - half), min(ny, y + half + 1), max(0, x - half), min(nx, x + half + 1)
        sello = np.asarray(cube[:, y0:y1, x0:x1], dtype=np.float64)
        q = (y - y0 + phase[0], x - x0 + phase[1])
        fondo = annulus_background_spectrum(sello, q, float(r_in), float(r_out),
                                            exclude_yx=(star[0] - y0, star[1] - x0), exclude_radius=float(excl))
        flujo, npix_eff = aperture_spectrum(sello, q, apertura)
        return np.asarray(flujo - fondo * npix_eff, dtype=np.float64), np.asarray(npix_eff, dtype=np.float64)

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
        return e.exposure_id, out, dw

    n_jobs = max(1, int(cfg.get("x01_perexp_max_workers", DEFAULT_MAX_WORKERS)))
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        filas = list(pool.map(una, usadas))
    medidas = {i: m for i, m, _ in filas}
    dwave = max(d for _, _, d in filas)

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

    extractions = {}
    for apertura, etiqueta in zip(apertures, etiquetas):
        m = [medidas[e.exposure_id][etiqueta] for e in usadas]
        apc = np.asarray([x["apcorr"] for x in m])
        cal = combine_weighted([np.vstack([x["obj_raw"][None], x["ctrl_raw"]]) * x["apcorr"][None, :] for x in m], w)
        raw = combine_weighted([np.vstack([x["obj_raw"][None], x["ctrl_raw"]]) for x in m], w)
        apcorr = np.sum(w[:, None] * apc, axis=0)
        npix_eff = combine_weighted([x["npix_eff"] for x in m], w)
        sigma = robust_sigma_axis0(cal[1:])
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
        product = SpectrumProduct(wave_A=wave_chain, flux=cal[0], flux_err=sigma, flux_err_emp=sigma,
                                  apcorr=apcorr, npix_eff=npix_eff, flags=flags, header=header)
        product.validate()
        extractions[etiqueta] = ApertureExtraction(
            product=product,
            raw_flux=raw[0],
            raw_flux_err=sigma / apcorr,
            raw_flux_err_emp=sigma / apcorr,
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
        "response_division": "no (cambio 3 del plan)",
    }
    return StageX01Product(extractions=extractions, qc=qc)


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
    "normalise",
]
