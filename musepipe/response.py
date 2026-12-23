"""La respuesta R(λ) de C2 por exposición: cuánta luz de un compañero puntual devuelve la medida (cambio 3).

Plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3, fila 3). La corrección de apertura
de C2 por exposición sale del MODELO de PSF de cada exposición, y el compañero real no es ese modelo. Es la primaria de
la exposición (la PSF verdadera, con su halo y su forma) ensanchada por el borrón del cambio 2 (``blur.py``), y su
anillo de 8–14 px se come parte de sus alas. R mide todo eso de una vez con una fuente falsa que es el compañero tal
como se ve:

* **La imagen.** En cada exposición, un recorte de 81 × 81 px de su primaria (``clean_primary_stamps``: no finitos a
  0; en ROXs 42B la componente A separada de la binaria canal a canal; la fuente de campo tapada con la imagen
  simétrica) ⊗ su borrón (``blur.convolve_blur``), dividida por la norma de la primaria del cubo COMBINADO (suma
  dentro de ``norm_radius_px`` del modelo de C1, alrededor de su centroide: ``primary_reference``). Así la fuente
  lleva la transparencia de esa exposición, como el compañero.
* **El brillo.** S(λ), el del compañero (``source_spectrum``): flux/apcorr de un espectro de PSF fitting declarado,
  no finitos interpolados, mediana corrida de 81 canales y suelo del 5 % de su mediana en 8400–8900 Å. El anillo es
  una mediana, así que la medida no es lineal y R depende un poco de S: por eso la fuente tiene el brillo del
  compañero y no uno cualquiera.
* **El sitio.** En cada posición de control, con la fase de píxel del compañero: un solo desplazamiento fraccionario
  (spline de orden 3) para todas las posiciones (``source_offset``), y cero a más de 30 px de su centro
  (``source_images``). La medida es la del compañero (``stage_x01_perexp.measure_response``):

      R_e(λ, c) = [F(cubo_e + S · fuente_c) − F(cubo_e)] · apcorr_e^normrad / S

* **La combinación.** Sobre las exposiciones, con los pesos del compañero; R(λ) es la mediana de los controles, sin
  suavizar (``median_over_controls``), y los canales sin R válida (no finita, ≤ 0.2 o ≥ 5) se interpolan en el índice
  de canal (``sanitize_response``). El compañero y los controles calibrados se dividen por R.

Prototipo que esto reproduce (``tests/test_x01_perexp_respuesta.py``): ``~/muse_noche_20261217_ensayo/respuesta.py``
(variante B) y ``arma.py``, con ``prepara`` de ``~/muse_noche_20261216_psf_companero/etapa1.py`` y ``estampas``,
``convoluciona`` de ``etapa1_borron.py``. Lo que el prototipo hace y aquí se conserva igual: el centroide de la
primaria es el del cubo combinado (la fuente cae donde caería el compañero si la exposición está algo desalineada);
el ángulo del borrón es el de las posiciones de B3; el relleno de la convolución es de 128 px.

Dónde está la primaria del combinado (cambio 18, 23-12; ``x01_perexp_response_center``). La estrella y el compañero
derivan juntos con λ (0.1–0.5 px, atmosférico), así que la fuente cae sobre el compañero solo si el centro de la
estrella y la posición del compañero se miden en la MISMA banda y con el MISMO método. ``"centroid"`` (sin la clave, lo
del prototipo) usa el centroide de disco en ``CENTROID_BANDS_A`` y la posición de C1p sale de un ajuste de PSF en
8800–9350 Å: en los dos runs finales la fuente quedaba a ~0.3 px del compañero en x. ``"companion_fit"``
(``fitted_primary_center``) ajusta la estrella como C1p al compañero. Medido en ``~/muse_sesion_20261223/arreglo_r`` y
``falsos_posicion`` (falsos a separación conocida: el ajuste los coloca a ≤ 0.03 px; el centroide, a ~0.2 px).

Dos propiedades del método, medidas (19-12) y que se conservan porque son las del prototipo:

* la norma suma todo lo que hay dentro de ``norm_radius_px``, sin restar pedestal: los cubos vienen con el cielo
  restado; un fondo plano p la subiría en p · π r² y bajaría R en la misma proporción;
* el desplazamiento fraccionario con spline de orden 3 suaviza el pico: con la primaria = el modelo, R = 1 a ≤ 3e-5
  en fase 0, pero 1 − 1.1e-3 en fase (0.37, 0.21) y 1 − 1.8e-3 en (0.5, 0.5) con FWHM 3.5 px (− 1.5e-3 y − 2.7e-3
  con 2.5 px). Sube el flujo del compañero en esa fracción.

Solo lee.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from scipy import ndimage

from .blur import centroid, convolve_blur, separate_primary

#: Semilado del recorte de la primaria (81 × 81 px; `etapa1.py`, `R_CUT`).
STAMP_HALF_PX = 40
#: La fuente es cero a más de este radio de su centro (`R_KEEP`).
KEEP_RADIUS_PX = 30.0
#: El compañero tiene que quedar fuera de la fuente: a más de KEEP_RADIUS_PX + esto de la primaria (el radio interior
#: del anillo de la medida). Si no, la fuente llevaría una copia del propio compañero. En los runs: 46.6 px (42B b) y
#: ~71 px (12 b).
COMPANION_CLEARANCE_PX = 8.0
#: Radio del disco con que se tapa la fuente de campo (`R_CAMPO`).
FIELD_SOURCE_RADIUS_PX = 5.0
#: Canales de la imagen mediana en que se mide el centroide de la primaria del combinado (`BANDAS_USADAS`).
CENTROID_BANDS_A = ((6300.0, 9350.0),)
#: De dónde sale el centro de la primaria del combinado (``x01_perexp_response_center``, cambio 18).
CENTER_METHODS = ("centroid", "companion_fit")
#: El ajuste de la primaria no puede irse más lejos que esto de la posición de B3 (0.34 y 0.41 px en los runs finales).
CENTER_MAX_SHIFT_PX = 1.0
#: Relleno de ceros de la convolución con el borrón (`etapa1_borron.py`, `NPAD`).
BLUR_NPAD = 128
#: Canales por bloque al limpiar y convolucionar (los del prototipo; el resultado no depende de él más que en el
#: redondeo: la separación de la binaria no desplaza en λ).
CHUNK_CHANNELS = 256
#: El brillo del compañero (`etapa1.py`, REGLA_v2): mediana corrida y suelo.
SOURCE_SMOOTH_CHANNELS = 81
SOURCE_FLOOR_FRACTION = 0.05
SOURCE_FLOOR_BAND_A = (8400.0, 8900.0)
#: Fuera de este intervalo, R no se cree y se interpola (`arma.py`).
VALID_RESPONSE = (0.2, 5.0)
#: Bandas de los resúmenes del QC (las de `arma.py`, `BAN`).
SUMMARY_BANDS_A = ((4800.0, 5700.0), (6547.8, 6577.8), (7000.0, 8000.0), (8400.0, 8900.0), (8900.0, 9300.0))


class ResponseError(RuntimeError):
    """La respuesta no se puede medir con las entradas dadas."""


# ------------------------------------------------------------------ el brillo del compañero
def source_spectrum(path, wave_A, *, max_dwave_A):
    """S(λ): el brillo del compañero, de un espectro de PSF fitting (``flux``/``apcorr``), y lo que el QC dice de él.

    Canal a canal con ``wave_A`` (mismo número de canales y |Δλ| ≤ ``max_dwave_A``). No finitos interpolados en el
    índice de canal, mediana corrida de ``SOURCE_SMOOTH_CHANNELS`` (bordes ``nearest``) y suelo de
    ``SOURCE_FLOOR_FRACTION`` × su mediana en ``SOURCE_FLOOR_BAND_A`` (calculada sobre ``wave_A``, como el prototipo).
    """

    from .qc.cube_qc import sha256_file

    path = Path(path)
    if not path.exists():
        raise ResponseError(f"no existe el espectro del brillo del compañero: {path}")
    t = fits.getdata(path, "SPECTRUM")
    faltan = [c for c in ("wave_A", "flux", "apcorr") if c not in t.columns.names]
    if faltan:
        raise ResponseError(f"{path.name} no trae {faltan}.")
    w = np.asarray(t["wave_A"], dtype=np.float64)
    wave_A = np.asarray(wave_A, dtype=np.float64)
    if w.size != wave_A.size:
        raise ResponseError(f"{path.name} tiene {w.size} canales y la cadena {wave_A.size}.")
    dw = float(np.max(np.abs(w - wave_A)))
    if not dw <= float(max_dwave_A):
        raise ResponseError(f"{path.name} se separa {dw:.4f} Å de la rejilla de la cadena.")
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.asarray(t["flux"], dtype=np.float64) / np.asarray(t["apcorr"], dtype=np.float64)
    ok = np.isfinite(s)
    if ok.sum() < 2:
        raise ResponseError(f"{path.name}: {int(ok.sum())} canales finitos de flux/apcorr.")
    if s.size < SOURCE_SMOOTH_CHANNELS:
        # Además de no tener sentido, `median_filter` 1-D de SciPy escribe fuera de su memoria cuando la ventana es
        # más larga que el array (medido el 19-12 con SciPy 1.15: el proceso aborta con «double free»).
        raise ResponseError(f"{path.name}: {s.size} canales, menos que la mediana corrida de {SOURCE_SMOOTH_CHANNELS}.")
    s = np.interp(np.arange(s.size), np.flatnonzero(ok), s[ok])
    s = ndimage.median_filter(s, size=SOURCE_SMOOTH_CHANNELS, mode="nearest")
    lo, hi = SOURCE_FLOOR_BAND_A
    rojo = (wave_A >= lo) & (wave_A <= hi)
    if not rojo.any():
        raise ResponseError(f"ningún canal en {lo}–{hi} Å para el suelo del brillo.")
    nivel = float(np.median(s[rojo]))
    if not (np.isfinite(nivel) and nivel > 0):
        raise ResponseError(f"{path.name}: la mediana del brillo en {lo}–{hi} Å es {nivel}; tiene que ser positiva.")
    S = np.maximum(s, SOURCE_FLOOR_FRACTION * nivel)
    info = {
        "path": str(path),
        "sha256": sha256_file(path),
        "column": "flux/apcorr",
        "max_abs_dwave_A": dw,
        "n_channels_interpolated": int((~ok).sum()),
        "smooth_channels": SOURCE_SMOOTH_CHANNELS,
        "floor_fraction": SOURCE_FLOOR_FRACTION,
        "floor_band_A": [float(lo), float(hi)],
        "median_floor_band": nivel,
        "fraction_at_floor": float(np.mean(s < SOURCE_FLOOR_FRACTION * nivel)),
    }
    return S, info


# ------------------------------------------------------------------ la primaria
@dataclass(frozen=True)
class StampCleaning:
    """Lo que se quita del recorte de la primaria antes de usarlo como fuente."""

    binary_ratio_coef: tuple | None = None       # f(λ) de la binaria (`np.polyval`), recortada a ≥ 0
    binary_offset_yx: tuple | None = None        # B respecto de A (px)
    field_offset_yx: tuple | None = None         # fuente de campo respecto de la primaria (px, B3)
    field_radius_px: float = FIELD_SOURCE_RADIUS_PX

    def as_qc(self):
        return {
            "binary": None if self.binary_offset_yx is None else {
                "offset_yx_px": [float(v) for v in self.binary_offset_yx],
                "ratio_line": [float(v) for v in self.binary_ratio_coef],
                "how": "componente A separada canal a canal (blur.separate_primary), f(λ) de la recta de C1, ≥ 0",
            },
            "field_source": None if self.field_offset_yx is None else {
                "offset_yx_px": [float(v) for v in self.field_offset_yx],
                "radius_px": float(self.field_radius_px),
                "how": "el disco se rellena con la imagen simétrica respecto de la primaria de B3",
            },
        }


def field_source_offset(positions_qc):
    """La fuente de campo respecto de la primaria (B3: ``field_source.pos_yx − primary.pos_yx``), o ``None``."""

    fs = (positions_qc or {}).get("field_source")
    if not isinstance(fs, dict):
        return None
    d = np.asarray(fs["pos_yx"], dtype=np.float64) - np.asarray(positions_qc["primary"]["pos_yx"], dtype=np.float64)
    return float(d[0]), float(d[1])


def clean_primary_stamps(cube, wave_A, center_int_yx, star_in_stamp_yx, cleaning=None, *, half_px=STAMP_HALF_PX,
                         chunk=CHUNK_CHANNELS):
    """El recorte [nz, 2h+1, 2h+1] de la primaria alrededor del píxel entero ``center_int_yx`` de ``cube`` (zyx).

    No finitos a 0; la componente A separada si ``cleaning`` declara binaria (f por canal, de ``wave_A``); la fuente
    de campo tapada con la imagen simétrica respecto de ``star_in_stamp_yx`` (la primaria de B3 dentro del recorte),
    como ``estampas`` del prototipo. ``cube`` puede ser un memmap: solo se lee el recorte.
    """

    cleaning = cleaning or StampCleaning()
    nz, ny, nx = (int(v) for v in np.shape(cube))
    y, x = (int(v) for v in center_int_yx)
    h = int(half_px)
    if y - h < 0 or x - h < 0 or y + h + 1 > ny or x + h + 1 > nx:
        raise ResponseError(f"el recorte de la primaria ({2 * h + 1} px en {(y, x)}) se sale del cubo {(ny, nx)}.")
    wave_A = np.asarray(wave_A, dtype=np.float64)
    if wave_A.size != nz:
        raise ResponseError(f"{wave_A.size} longitudes de onda para {nz} canales.")
    n = 2 * h + 1
    out = np.empty((nz, n, n), dtype=np.float64)
    disco = None
    if cleaning.field_offset_yx is not None:
        yy, xx = np.indices((n, n), dtype=float)
        c = np.asarray(star_in_stamp_yx, dtype=np.float64)
        cf = c + np.asarray(cleaning.field_offset_yx, dtype=np.float64)
        disco = np.hypot(yy - cf[0], xx - cf[1]) <= float(cleaning.field_radius_px)
        ym = np.clip(np.round(2 * c[0] - yy[disco]).astype(int), 0, n - 1)
        xm = np.clip(np.round(2 * c[1] - xx[disco]).astype(int), 0, n - 1)
    for z1 in range(0, nz, int(chunk)):
        z2 = min(nz, z1 + int(chunk))
        st = np.asarray(cube[z1:z2, y - h:y + h + 1, x - h:x + h + 1]).astype(np.float64)
        st = np.where(np.isfinite(st), st, 0.0)
        if cleaning.binary_offset_yx is not None:
            f = np.clip(np.polyval(cleaning.binary_ratio_coef, wave_A[z1:z2]), 0.0, None)
            st = separate_primary(st, f, np.asarray(cleaning.binary_offset_yx, dtype=np.float64))
        if disco is not None:
            st[:, disco] = st[:, ym, xm]
        out[z1:z2] = st
    return out


@dataclass(frozen=True)
class PrimaryReference:
    """La primaria del cubo combinado: dónde está su centroide y cuánta luz tiene en cada canal."""

    frac0_yx: np.ndarray             # centroide − píxel entero del recorte (px)
    norm: np.ndarray                 # [nz] suma dentro de `norm_radius_px` alrededor del centroide
    valid: np.ndarray                # [nz] norma finita y positiva
    norm_radius_px: float

    def as_qc(self):
        return {
            "centroid_minus_integer_pixel_yx": [float(v) for v in self.frac0_yx],
            "norm_radius_px": float(self.norm_radius_px),
            "n_channels_without_norm": int(np.sum(~self.valid)),
        }


def fitted_primary_center(stamps, wave_A, star_yx, center_int_yx, model_doc, *, band_A, stamp_half_size,
                          background, bad_windows_A=()):
    """El centro de la primaria del combinado medido como C1p mide al compañero (cambio 18).

    Colapsa el recorte limpio en ``band_A`` (la del compañero, con ``collapse_band`` de B3) y ajusta la PSF de C1 en un
    sello del mismo tamaño y con el mismo fondo (``fit_psf_position``). Devuelve el centro ``(y, x)`` en el marco de
    ``center_int_yx`` y lo que el QC dice de él.
    """

    from .stages.stage01c_localize import collapse_band
    from .stages.stage_c1p_psf_position import fit_psf_position, psf_template

    stamps = np.asarray(stamps, dtype=np.float64)
    h = (stamps.shape[1] - 1) // 2
    ic = np.asarray(center_int_yx, dtype=np.float64)
    c_st = np.asarray(star_yx, dtype=np.float64) - ic + h
    band = [float(v) for v in band_A]
    try:
        img = collapse_band(stamps, np.asarray(wave_A, dtype=np.float64), band, bad_windows_A=bad_windows_A)
        fit = fit_psf_position(img, c_st, psf_template(model_doc, band), stamp_half_size=int(stamp_half_size),
                               background=str(background))
    except RuntimeError as exc:
        raise ResponseError(f"no se puede ajustar la primaria del combinado en {band} Å: {exc}") from exc
    c = np.array([fit["y"], fit["x"]])
    if not (fit["success"] and np.all(np.isfinite([*c, fit["ey"], fit["ex"]]))):
        raise ResponseError(f"el ajuste de la primaria del combinado no converge o no da errores finitos: {fit}")
    d = float(np.hypot(*(c - c_st)))
    if not d <= CENTER_MAX_SHIFT_PX:
        raise ResponseError(f"el ajuste pone la primaria a {d:.3f} px de la de B3 (> {CENTER_MAX_SHIFT_PX:g}).")
    info = {
        "band_A": band,
        "profile": "psf_c1",
        "stamp_half_size_px": int(stamp_half_size),
        "background": str(background),
        "ey_px": float(fit["ey"]),
        "ex_px": float(fit["ex"]),
        "distance_to_b3_px": d,
    }
    return ic + (c - h), info


def primary_reference(stamps, wave_A, star_yx, center_int_yx, norm_radius_px, *, bands_A=CENTROID_BANDS_A,
                      center_yx=None):
    """Centroide y norma de la primaria del combinado (``prepara`` del prototipo).

    ``stamps`` es el recorte limpio (``clean_primary_stamps``) alrededor de ``center_int_yx``; ``star_yx`` la posición
    de B3 en el mismo marco. El centroide se itera desde la de B3 sobre la mediana de los canales de ``bands_A``.
    Con ``center_yx`` (``fitted_primary_center``, en el marco de ``star_yx``) el centro es ese y ``bands_A`` no se usa.
    """

    stamps = np.asarray(stamps, dtype=np.float64)
    nz, n, _ = stamps.shape
    h = (n - 1) // 2
    ic = np.asarray(center_int_yx, dtype=np.float64)
    if center_yx is None:
        wave_A = np.asarray(wave_A, dtype=np.float64)
        usados = np.zeros(nz, dtype=bool)
        for lo, hi in bands_A:
            usados |= (wave_A >= float(lo)) & (wave_A <= float(hi))
        if not usados.any():
            raise ResponseError(f"ningún canal en {list(bands_A)} para el centroide de la primaria.")
        star = np.asarray(star_yx, dtype=np.float64)
        c_st = star - ic + h
        img = np.median(stamps[usados], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cA = centroid(img, c_st)
        if not np.all(np.isfinite(cA)):
            raise ResponseError("sin luz positiva alrededor de la primaria del combinado: no hay centroide.")
        frac0 = (star + (cA - c_st)) - ic
    else:
        frac0 = np.asarray(center_yx, dtype=np.float64) - ic
    yy, xx = np.indices((n, n), dtype=float)
    r = np.hypot(yy - (h + frac0[0]), xx - (h + frac0[1]))
    norm = stamps[:, r <= float(norm_radius_px)].sum(axis=1)
    valid = np.isfinite(norm) & (norm > 0)
    return PrimaryReference(frac0_yx=frac0, norm=norm, valid=valid, norm_radius_px=float(norm_radius_px))


# ------------------------------------------------------------------ la fuente
def source_offset(phase_yx, frac0_yx):
    """El desplazamiento que lleva el centroide de la primaria a la fase de píxel del compañero.

    Devuelve ``(fr, di)``: la parte fraccionaria en [0, 1), con que se desplaza la imagen, y la entera, que va al
    colocarla. El centro de la fuente queda en ``h + fase − di`` dentro de su recorte.
    """

    fr = np.asarray(phase_yx, dtype=np.float64) - np.asarray(frac0_yx, dtype=np.float64)
    di = np.floor(fr).astype(int)
    return fr - di, di


def source_images(stamps, kernel_px, angle, fr, reference, *, keep_radius_px=KEEP_RADIUS_PX, npad=BLUR_NPAD,
                  chunk=CHUNK_CHANNELS):
    """La fuente de UNA exposición, canal a canal y con brillo 1: (``stamps`` ⊗ K) desplazada ``fr`` / norma.

    ``kernel_px`` = (σ_r, σ_t) del borrón, o ``None`` sin borrón (la variante «S» del prototipo; con (0, 0) es lo
    mismo, al bit). La norma y los canales válidos son los del combinado (``reference``); un canal no válido da 0.
    Cero a más de ``keep_radius_px`` del centro de la fuente.
    """

    stamps = np.asarray(stamps, dtype=np.float64)
    nz, n, _ = stamps.shape
    h = (n - 1) // 2
    fr = np.asarray(fr, dtype=np.float64)
    norm, valid = np.asarray(reference.norm), np.asarray(reference.valid)
    esc = np.where(valid, 1 / np.where(valid, norm, 1), 0)
    out = np.empty_like(stamps)
    for z1 in range(0, nz, int(chunk)):
        z2 = min(nz, z1 + int(chunk))
        q = stamps[z1:z2] if kernel_px is None else convolve_blur(stamps[z1:z2], float(kernel_px[0]),
                                                                    float(kernel_px[1]), float(angle), npad=npad)
        for j in range(q.shape[0]):
            out[z1 + j] = ndimage.shift(q[j], fr, order=3, mode="constant", cval=0.0) * esc[z1 + j]
    yy, xx = np.indices((n, n), dtype=float)
    f0 = np.asarray(reference.frac0_yx, dtype=np.float64)
    rr = np.hypot(yy - (h + f0[0] + fr[0]), xx - (h + f0[1] + fr[1]))
    out[:, rr > float(keep_radius_px)] = 0
    return out


# ------------------------------------------------------------------ la combinación
def median_over_controls(by_control):
    """R(λ) sin limpiar: la mediana de los controles ([n_controles, nz]), sin suavizar."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # canales sin ningún control finito (el láser)
        return np.nanmedian(np.asarray(by_control, dtype=np.float64), axis=0)


def sanitize_response(raw, *, valid_range=VALID_RESPONSE):
    """R con los canales no válidos (no finitos, ≤ lo, ≥ hi) interpolados en el índice de canal; y cuáles eran."""

    raw = np.asarray(raw, dtype=np.float64)
    lo, hi = (float(v) for v in valid_range)
    ok = np.isfinite(raw) & (raw > lo) & (raw < hi)
    if ok.sum() < 2:
        raise ResponseError(f"{int(ok.sum())} canales con R en ({lo}, {hi}): no hay respuesta que interpolar.")
    return np.interp(np.arange(raw.size), np.flatnonzero(ok), raw[ok]), ~ok


def band_medians(wave_A, values, bands_A=SUMMARY_BANDS_A):
    """Mediana de ``values`` (último eje = λ) en cada banda, para el QC."""

    wave_A = np.asarray(wave_A, dtype=np.float64)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for lo, hi in bands_A:
            k = (wave_A >= lo) & (wave_A <= hi)
            v = float(np.nanmedian(np.asarray(values)[..., k])) if k.any() else float("nan")
            out[f"{lo:g}-{hi:g}"] = v
    return out


__all__ = [
    "BLUR_NPAD",
    "CENTER_MAX_SHIFT_PX",
    "CENTER_METHODS",
    "CENTROID_BANDS_A",
    "COMPANION_CLEARANCE_PX",
    "FIELD_SOURCE_RADIUS_PX",
    "KEEP_RADIUS_PX",
    "PrimaryReference",
    "ResponseError",
    "STAMP_HALF_PX",
    "StampCleaning",
    "SUMMARY_BANDS_A",
    "VALID_RESPONSE",
    "band_medians",
    "clean_primary_stamps",
    "field_source_offset",
    "fitted_primary_center",
    "median_over_controls",
    "primary_reference",
    "sanitize_response",
    "source_images",
    "source_offset",
    "source_spectrum",
]
