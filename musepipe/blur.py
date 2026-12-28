"""El borrón por exposición: cuánto más ancho que la primaria sale el compañero (cambio 2 de la re-corrida final).

El compañero no es la primaria desplazada: en cada exposición su núcleo sale algo más ancho (pruebas del 15 y 16-12).
Se modela como ``a · [K ⊗ P](x − x₀) + plano``, con

* ``P`` la imagen de la primaria de la MISMA exposición y banda: un recorte de 25 × 25 px alrededor de su centroide,
  sin no finitos, normalizado a suma 1; en ROXs 42B, la componente A separada de la binaria (``separate_primary``);
* ``K`` una gaussiana elíptica con ``σ_r`` en la dirección primaria → compañero y ``σ_t`` perpendicular.

Se ajusta en r ≤ 6 px del compañero, sobre la imagen media de la banda 8400–8900 Å de la exposición alineada al plan
del cubo combinado, con la varianza de STAT como peso relativo (solo pondera el ajuste: el error del espectro sale de
los controles). La convolución y el desplazamiento van en el espacio de Fourier, así que σ = 0 es la identidad exacta,
sin remuestreo.

Regla del núcleo de cada exposición (``choose_kernels``): el suyo si el ajuste es bueno y su FWHM ≤ 2 px; si no, la
mediana de su noche (σ_r y σ_t por separado, sobre las exposiciones fiables de esa noche). Una noche sin ninguna
exposición fiable es un error: no hay de dónde sacar su núcleo.

Prototipos (fuera del repo), que este módulo reproduce al bit (``tests/test_blur_borron.py``):

* la medida, ``~/muse_sesion_20261215/ancho_nucleo/nucleo.py`` (15-12; banda «principal»); su salida es
  ``~/muse_noche_20261216_psf_companero/borron_<obj>.json``;
* la regla de la noche y la convolución, ``nucleos`` y ``convoluciona`` de
  ``~/muse_noche_20261216_psf_companero/etapa1_borron.py``, que usó el ensayo de la re-corrida (17-12).

Lo que el prototipo hace y aquí se conserva igual: la fuente de campo de ROXs 42B (16 px) no se tapa en el recorte de
la primaria (si cae dentro, solo cambia la normalización de ``P``, que absorbe la amplitud; queda fuera de la ventana
del ajuste); el FWHM de ``K`` se publica como 2.355 · √((σ_r² + σ_t²)/2).

Solo lee. La etapa que lo usa (la respuesta R(λ) de C2 por exposición) es el cambio 3.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

#: La banda en que se mide el borrón (plan de la re-corrida, § 3, fila 2): sin líneas fuertes y con el compañero
#: brillante. Que valga también en Hα es un supuesto (de ahí el 5 % de sistemático de 12 b, punto g del plan).
DEFAULT_BAND_A = (8400.0, 8900.0)
#: Por encima de este FWHM de K (px) la medida de una exposición no se cree y toma la mediana de su noche.
DEFAULT_FWHM_MAX_PX = 2.0
#: Semilado del recorte de la primaria (25 × 25 px).
STAMP_HALF_PX = 12
#: Semilado de la ventana del ajuste (17 × 17 px) y radio de los píxeles que entran.
FIT_HALF_PX = 8
FIT_RADIUS_PX = 6.0
#: Lado del relleno de ceros del modelo (la primaria de 25 px cabe con margen para su desplazamiento).
MODEL_NPAD = 64
#: El factor σ → FWHM del prototipo (redondeado; el umbral de 2 px se aplica sobre este número).
FWHM_PER_SIGMA = 2.355
#: Pocos píxeles finitos en el disco del ajuste: no se ajusta.
MIN_FIT_PIXELS = 30
#: Límites del ajuste: σ en [0, 4] px; el centro, a ±1.5 px de la posición dada (a ±1.49 cuenta como tope).
SIGMA_MAX_PX = 4.0
CENTER_BOX_PX = 1.5
CENTER_AT_BOUND_PX = 1.49
SIGMA_START_PX = 0.7
MAX_NFEV = 400
#: Centroide de la primaria: radio y pasadas.
CENTROID_RADIUS_PX = 2.5
CENTROID_ITERATIONS = 8


class BlurError(RuntimeError):
    """El borrón no se puede medir o elegir con las entradas dadas."""


# ------------------------------------------------------------------ geometría y Fourier
def direction_angle(d_yx) -> float:
    """Ángulo de la dirección ``d = (dy, dx)`` tal que ``(cos, sen) = d/|d|``: la convención de ``BlurModel``."""

    return float(np.arctan2(d_yx[1], d_yx[0]))


def _fourier_axes(npad, angle):
    ky, kx = np.meshgrid(np.fft.fftfreq(npad), np.fft.fftfreq(npad), indexing="ij")
    c, s = np.cos(angle), np.sin(angle)
    ku = ky * c + kx * s                    # frecuencia a lo largo de la dirección radial
    kv = -ky * s + kx * c                   # tangencial
    return ky, kx, ku, kv


class BlurModel:
    """``a · [K ⊗ P]`` desplazado, evaluado en un recorte de (2·FIT_HALF_PX + 1)² con su centro entero en (Yi, Xi).

    ``stamp`` es P (2-D), ``stamp_center_yx`` el centro de la primaria dentro del recorte y ``angle`` la dirección
    primaria → objetivo (``direction_angle``), que orienta σ_r.
    """

    def __init__(self, stamp, stamp_center_yx, angle, *, npad=MODEL_NPAD):
        stamp = np.asarray(stamp)
        if stamp.ndim != 2 or max(stamp.shape) > npad:
            raise BlurError(f"el recorte de la primaria {stamp.shape} no cabe en el relleno de {npad}.")
        pad = np.zeros((npad, npad))
        pad[:stamp.shape[0], :stamp.shape[1]] = stamp
        self.F = np.fft.fft2(pad)
        self.cP = np.asarray(stamp_center_yx, float)
        self.ky, self.kx, self.ku, self.kv = _fourier_axes(npad, angle)

    def image(self, amplitude, yc, xc, sigma_r, sigma_t, Yi, Xi):
        """La fuente con centro en (yc, xc), en la ventana de centro entero (Yi, Xi)."""

        hm = FIT_HALF_PX
        ty, tx = yc - Yi + hm - self.cP[0], xc - Xi + hm - self.cP[1]
        K = np.exp(-2 * np.pi ** 2 * (sigma_r ** 2 * self.ku ** 2 + sigma_t ** 2 * self.kv ** 2))
        ph = np.exp(-2j * np.pi * (self.ky * ty + self.kx * tx))
        g = np.real(np.fft.ifft2(self.F * K * ph))
        return amplitude * g[:2 * hm + 1, :2 * hm + 1]


def convolve_blur(images, sigma_r, sigma_t, angle, *, npad):
    """``K ⊗ images``, imagen a imagen (``images``: [nz, ny, nx] o [ny, nx]); K gaussiana elíptica en Fourier.

    σ_r va en la dirección ``angle`` (``direction_angle`` de primaria → compañero). Relleno de ceros hasta
    ``npad`` × ``npad`` (el ensayo del 17-12 usó 128 para sus recortes de 81 px). σ = 0 devuelve una copia exacta.
    El flujo se conserva (K(0) = 1) salvo lo que el ensanchamiento saque del recorte.
    """

    st = np.asarray(images)
    plano = st.ndim == 2
    if plano:
        st = st[None]
    if st.ndim != 3:
        raise BlurError(f"se esperaba [nz, ny, nx] o [ny, nx], no {np.asarray(images).shape}.")
    if sigma_r < 0 or sigma_t < 0:
        raise BlurError(f"σ negativa: σ_r = {sigma_r}, σ_t = {sigma_t}.")
    if sigma_r == 0.0 and sigma_t == 0.0:
        out = st.copy()
        return out[0] if plano else out
    nz, ny, nx = st.shape
    if max(ny, nx) > npad:
        raise BlurError(f"las imágenes ({ny} × {nx}) no caben en el relleno de {npad}.")
    pad = np.zeros((nz, npad, npad))
    pad[:, :ny, :nx] = st
    _ky, _kx, ku, kv = _fourier_axes(npad, angle)
    K = np.exp(-2 * np.pi ** 2 * (sigma_r ** 2 * ku ** 2 + sigma_t ** 2 * kv ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(pad, axes=(1, 2)) * K[None], axes=(1, 2)))[:, :ny, :nx]
    return out[0] if plano else out


# ------------------------------------------------------------------ la primaria
def centroid(img, c, r=CENTROID_RADIUS_PX, iterations=CENTROID_ITERATIONS):
    """Centroide iterado en un disco de radio ``r`` (pesos positivos), desde ``c`` = (y, x)."""

    yy, xx = np.indices(img.shape, dtype=float)
    c = np.array(c, float)
    for _ in range(iterations):
        mk = (np.hypot(yy - c[0], xx - c[1]) <= r) & np.isfinite(img)
        wgt = np.clip(np.where(mk, img, 0.0), 0, None)
        c = np.array([(wgt * yy).sum() / wgt.sum(), (wgt * xx).sum() / wgt.sum()])
    return c


def separate_primary(stack, ratio, offset_yx):
    """Componente A de la escena ``A + f · A(x − off)``, canal a canal: ``I − f S + f² S² − f³ S³``.

    ``stack`` [nz, ny, nx], ``ratio`` = f por canal [nz], ``offset_yx`` el desplazamiento de B respecto de A (px).
    S es el desplazamiento por ``offset_yx`` (spline de orden 3, ceros fuera). El error es de orden f⁴.
    """

    stack = np.asarray(stack)
    f = np.asarray(ratio)
    out = stack.copy()
    for k in (1, 2, 3):
        sh = ndimage.shift(stack, (0.0, k * offset_yx[0], k * offset_yx[1]), order=3, mode="constant", cval=0.0)
        out += ((-f) ** k)[:, None, None] * sh
    return out


def binary_ratio_line(psfao_params_csv):
    """f(λ) de la binaria: recta por mínimos cuadrados a ``flux_ratio`` de C1 (``stage_e01_psfao_params.csv``).

    Devuelve los coeficientes (``np.polyval``) y la dispersión de los puntos alrededor de la recta.
    """

    with open(psfao_params_csv, newline="", encoding="utf-8") as h:
        filas = list(csv.DictReader(h))
    if not filas or "flux_ratio" not in filas[0]:
        raise BlurError(f"{psfao_params_csv}: sin columna `flux_ratio`; ¿C1 ajustó la binaria?")
    lam = np.array([float(r["lambda_A"]) for r in filas])
    f = np.array([float(r["flux_ratio"]) for r in filas])
    ok = np.isfinite(lam) & np.isfinite(f)
    if ok.sum() < 2:
        raise BlurError(f"{psfao_params_csv}: {int(ok.sum())} valores de `flux_ratio`; hacen falta dos.")
    p = np.polyfit(lam[ok], f[ok], 1)
    return p, float(np.std(f[ok] - np.polyval(p, lam[ok])))


def binary_for_band(cfg, positions_qc, psfao_params_csv, band_A=DEFAULT_BAND_A):
    """``(f, offset_yx)`` de la binaria en el centro de la banda, o ``None`` si el run no declara binaria.

    El desplazamiento es el de C1 (``binary_offset_px``: la astrometría publicada, o el knob explícito); f, la recta
    de ``binary_ratio_line`` en el centro de la banda, recortada a ≥ 0.
    """

    from .stages.stage_e01_psf import binary_offset_px

    off = binary_offset_px(cfg, positions_qc)
    if off is None:
        return None
    if not Path(psfao_params_csv).exists():
        raise BlurError(f"el run declara binaria pero falta {psfao_params_csv} (C1).")
    coef, _ = binary_ratio_line(psfao_params_csv)
    lo, hi = (float(v) for v in band_A)
    return float(np.clip(np.polyval(coef, (lo + hi) / 2), 0, None)), np.asarray(off, float)


def primary_stamp(img, star_yx, binary=None):
    """P (recorte de 25 × 25, suma 1), su centro dentro del recorte y el centroide de la primaria en ``img``.

    ``binary`` = ``(f, offset_yx)`` separa la componente A (``separate_primary``) antes de normalizar.
    """

    hp = STAMP_HALF_PX
    with np.errstate(invalid="ignore", divide="ignore"):
        cs = centroid(np.where(np.isfinite(img), img, 0.0), star_yx)
    if not np.all(np.isfinite(cs)):
        raise BlurError(f"sin luz positiva alrededor de {tuple(star_yx)}: no hay centroide de la primaria.")
    ic = np.round(cs).astype(int)
    if ic[0] - hp < 0 or ic[1] - hp < 0 or ic[0] + hp + 1 > img.shape[0] or ic[1] + hp + 1 > img.shape[1]:
        raise BlurError(f"el recorte de la primaria en {cs} se sale de la imagen {img.shape}.")
    P = img[ic[0] - hp:ic[0] + hp + 1, ic[1] - hp:ic[1] + hp + 1].astype(float)
    P = np.where(np.isfinite(P), P, 0.0)
    if binary is not None:
        f, off = binary
        P = separate_primary(P[None], np.array([f]), off)[0]
    return P / P.sum(), cs - ic + hp, cs


# ------------------------------------------------------------------ el ajuste
def fit_blur(model, data, var, yx0):
    """Ajusta ``a · [K ⊗ P](x − x₀) + plano`` en r ≤ FIT_RADIUS_PX de ``yx0``.

    Devuelve un dict: ``ok``, y si hubo ajuste ``amplitude``, ``y_px``, ``x_px``, ``sigma_r_px``, ``sigma_t_px``,
    ``fwhm_px``, ``chi2_nu``; si no, ``reason``. ``ok`` es falso si el ajuste no converge, la amplitud es ~0 o el centro
    toca el borde de su caja de ±1.5 px.
    """

    hm, rf = FIT_HALF_PX, FIT_RADIUS_PX
    Yi, Xi = int(round(yx0[0])), int(round(yx0[1]))
    if Yi - hm < 0 or Xi - hm < 0 or Yi + hm + 1 > data.shape[0] or Xi + hm + 1 > data.shape[1]:
        return dict(ok=False, reason="la ventana del ajuste se sale de la imagen")
    ys, xs = np.mgrid[-hm:hm + 1, -hm:hm + 1]
    d = data[Yi - hm:Yi + hm + 1, Xi - hm:Xi + hm + 1]
    v = var[Yi - hm:Yi + hm + 1, Xi - hm:Xi + hm + 1]
    m = (np.hypot(ys + Yi - yx0[0], xs + Xi - yx0[1]) <= rf) & np.isfinite(d) & np.isfinite(v) & (v > 0)
    if m.sum() < MIN_FIT_PIXELS:
        return dict(ok=False, reason="pocos píxeles")
    w = 1.0 / np.sqrt(v[m])
    a0 = max(float(np.nansum(d[m] - np.nanmedian(d[m]))), 1e-6)

    def res(p):
        a, yc, xc, sr, st, b0, by, bx = p
        M = model.image(a, yc, xc, sr, st, Yi, Xi) + b0 + by * ys + bx * xs
        return ((d - M)[m]) * w

    p0 = [a0, yx0[0], yx0[1], SIGMA_START_PX, SIGMA_START_PX, float(np.nanmedian(d[m])), 0.0, 0.0]
    lo = [0.0, yx0[0] - CENTER_BOX_PX, yx0[1] - CENTER_BOX_PX, 0.0, 0.0, -np.inf, -np.inf, -np.inf]
    hi = [np.inf, yx0[0] + CENTER_BOX_PX, yx0[1] + CENTER_BOX_PX, SIGMA_MAX_PX, SIGMA_MAX_PX, np.inf, np.inf, np.inf]
    try:
        r = least_squares(res, p0, bounds=(lo, hi), x_scale="jac", max_nfev=MAX_NFEV)
    except Exception as exc:                          # noqa: BLE001 - el prototipo tampoco para: la exposición cae a la noche
        return dict(ok=False, reason=str(exc))
    a, yc, xc, sr, st = r.x[:5]
    tope = (a <= 1e-9) or abs(yc - yx0[0]) > CENTER_AT_BOUND_PX or abs(xc - yx0[1]) > CENTER_AT_BOUND_PX
    fw = FWHM_PER_SIGMA * float(np.sqrt((sr ** 2 + st ** 2) / 2))
    return dict(ok=bool(r.success and not tope), amplitude=float(a), y_px=float(yc), x_px=float(xc),
                sigma_r_px=float(sr), sigma_t_px=float(st), fwhm_px=fw,
                chi2_nu=float(np.sum(r.fun ** 2) / max(m.sum() - 8, 1)))


def measure_image_blur(data, var, *, companion_yx, primary_yx, binary=None):
    """El borrón de una imagen (la media de la banda de una exposición): P de la primaria, el ajuste del compañero.

    Posiciones en el marco de ``data``; la de la primaria es el punto de partida de su centroide. Devuelve el dict de
    ``fit_blur`` más ``angle_rad`` (la dirección primaria → compañero con que se orientó K).
    """

    P, cP, cs = primary_stamp(data, np.asarray(primary_yx, float), binary)
    comp = np.asarray(companion_yx, float)
    ang = direction_angle(comp - cs)
    out = fit_blur(BlurModel(P, cP, ang), data, var, comp)
    out["angle_rad"] = ang
    out["primary_centroid_yx"] = [float(cs[0]), float(cs[1])]
    return out


def band_channels(wave_A, band_A=DEFAULT_BAND_A):
    """``(z1, z2)`` del primer canal y uno más del último con λ en [lo, hi]."""

    wave_A = np.asarray(wave_A, float)
    lo, hi = (float(v) for v in band_A)
    zz = np.flatnonzero((wave_A >= lo) & (wave_A <= hi))
    if zz.size == 0:
        raise BlurError(f"ningún canal en {lo}–{hi} Å (eje {wave_A.min():.1f}–{wave_A.max():.1f}).")
    return int(zz[0]), int(zz[-1]) + 1


def band_image(exposure, plan, z1, z2):
    """Imagen media de los canales [z1, z2) de una exposición alineada al plan, y su varianza (STAT / n²)."""

    from astropy.io import fits

    from .reduction.stream_combine import _aligned_chunk

    with fits.open(exposure.file, memmap=True) as h:
        Dc, Vc, _ = _aligned_chunk(exposure, plan, h, z1, z2)
    n = np.sum(np.isfinite(Dc), axis=0)
    D = np.nanmean(Dc, axis=0)
    V = np.nansum(Vc, axis=0) / np.maximum(n, 1) ** 2
    return D, V


def measure_blur(plan, exposures, *, companion_yx, primary_yx, band_A=DEFAULT_BAND_A, binary=None,
                 max_workers=1):
    """El borrón de cada exposición, en la banda dada; filas en el orden de ``exposures`` con su ``exposure_id``.

    ``companion_yx`` y ``primary_yx`` en el marco del plan (la ventana de ``crop_npix`` de ``_aligned_chunk``; la
    cadena está desplazada por el recorte de B1: ``stage_x01_perexp.chain_window_offset``).
    """

    import warnings

    from .reduction.stream_combine import wavelength_axis

    z1, z2 = band_channels(wavelength_axis(plan), band_A)

    def una(e):
        D, V = band_image(e, plan, z1, z2)
        fila = measure_image_blur(D, V, companion_yx=companion_yx, primary_yx=primary_yx, binary=binary)
        return dict(exposure_id=e.exposure_id, **fila)

    exposures = list(exposures)
    # Los píxeles sin ningún canal finito avisan en `nanmean`; el filtro de avisos es global (también para los
    # hilos), así que se pone una vez, fuera de ellos.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if int(max_workers) <= 1:
            return [una(e) for e in exposures]
        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            return list(pool.map(una, exposures))


# ------------------------------------------------------------------ el núcleo de cada exposición
def night_of(exposure_id) -> str:
    """La noche de una exposición: el prefijo de su ``exposure_id`` hasta el primer ``_`` (``2022-08-29``)."""

    return str(exposure_id).split("_")[0]


@dataclass(frozen=True)
class BlurKernels:
    """El núcleo (σ_r, σ_t) que usa cada exposición y de dónde sale."""

    exposure_ids: tuple
    kernels_px: np.ndarray           # [n, 2]: σ_r, σ_t
    reliable: tuple                  # la medida propia se cree
    night_medians_px: dict           # noche → (σ_r, σ_t)
    fwhm_max_px: float

    def kernel(self, exposure_id):
        i = self.exposure_ids.index(exposure_id)
        return float(self.kernels_px[i, 0]), float(self.kernels_px[i, 1])

    def as_qc(self):
        return {
            "fwhm_max_px": float(self.fwhm_max_px),
            "rule": "la medida propia si el ajuste es bueno y FWHM_K <= fwhm_max_px; si no, la mediana de su noche",
            "night_medians_px": {k: [float(v[0]), float(v[1])] for k, v in self.night_medians_px.items()},
            "exposures": [
                {"exposure_id": i, "reliable": bool(r), "sigma_r_px": float(k[0]), "sigma_t_px": float(k[1]),
                 "source": "exposure" if r else "night_median"}
                for i, r, k in zip(self.exposure_ids, self.reliable, self.kernels_px)
            ],
        }


def choose_kernels(rows, exposure_ids, *, fwhm_max_px=DEFAULT_FWHM_MAX_PX):
    """Aplica la regla del núcleo a las filas de ``measure_blur`` para las exposiciones ``exposure_ids``.

    Las filas tienen que ser exactamente las de esas exposiciones (una errata dejaría una exposición sin núcleo o
    metería en la mediana una que no se usa). Una exposición es fiable si ``ok`` y ``fwhm_px`` ≤ ``fwhm_max_px``.
    """

    ids = [str(i) for i in exposure_ids]
    if len(set(ids)) != len(ids):
        raise BlurError("exposiciones repetidas.")
    rows = list(rows)
    med = {str(f["exposure_id"]): f for f in rows}
    if len(med) != len(rows) or set(ids) != set(med):
        faltan, sobran = sorted(set(ids) - set(med)), sorted(set(med) - set(ids))
        raise BlurError(f"las filas del borrón no son las de las exposiciones: faltan {faltan[:3]}, sobran {sobran[:3]}.")
    buena = {i: bool(med[i].get("ok")) and float(med[i]["fwhm_px"]) <= float(fwhm_max_px) for i in ids}
    noche = {}
    for i in ids:
        if buena[i]:
            noche.setdefault(night_of(i), []).append((float(med[i]["sigma_r_px"]), float(med[i]["sigma_t_px"])))
    mn = {n: (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))) for n, vs in noche.items()}
    sin = sorted({night_of(i) for i in ids} - set(mn))
    if sin:
        raise BlurError(f"la noche {sin[0]} no tiene ninguna exposición con medida fiable del borrón.")
    k = [(float(med[i]["sigma_r_px"]), float(med[i]["sigma_t_px"])) if buena[i] else mn[night_of(i)] for i in ids]
    return BlurKernels(exposure_ids=tuple(ids), kernels_px=np.asarray(k, float),
                       reliable=tuple(buena[i] for i in ids), night_medians_px=dict(sorted(mn.items())),
                       fwhm_max_px=float(fwhm_max_px))


__all__ = [
    "BlurError",
    "BlurKernels",
    "BlurModel",
    "DEFAULT_BAND_A",
    "DEFAULT_FWHM_MAX_PX",
    "band_channels",
    "band_image",
    "binary_for_band",
    "binary_ratio_line",
    "centroid",
    "choose_kernels",
    "convolve_blur",
    "direction_angle",
    "fit_blur",
    "measure_blur",
    "measure_image_blur",
    "night_of",
    "primary_stamp",
    "separate_primary",
]
