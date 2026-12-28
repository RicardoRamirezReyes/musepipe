"""Stage H04r/E4r: el rendimiento de Hα medido con la fuente de R (cambio 5 de la re-corrida final, 19-12).

Plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3 fila 5; decisión 2 del autor, opción
A, 18-12: «una E4 nueva que inyecte la línea con la misma fuente que R»). Prototipo:
`~/muse_noche_20261218_e4_nueva/` (`inyecta.py` y `lee.py`, regla 688ea367…), que dio T(5) = 0.9978 (ROXs 12 b) y
0.9964 (ROXs 42B b), lectura T1.

C2 por exposición con la respuesta (cambios 1–3) divide el compañero por R(λ), medida poniendo en los controles la
primaria de cada exposición ⊗ su borrón con el brillo del compañero. Lo que R no corrige es lo que le pasa a una LÍNEA:
el filtro de E1 y su continuo local, y el anillo con la luz de la línea. Esta etapa lo mide:

1. En cada exposición usada por C2, en una ventana alrededor de Hα: la MISMA fuente de R (``prepare_response`` y
   ``response.source_images`` del cambio 3) con una línea gaussiana de FWHM = LSF × factor de plantilla, en las
   posiciones de control con la fase de píxel del compañero, a varios niveles; Aperture (la caja de C2, el anillo de
   C2, ``apcorr`` del radio de normalización de esa exposición) con y sin la línea.
2. Las medidas se combinan con los pesos del compañero de C2 y se dividen por la R de C2.
3. El filtro de E1 (rama del objeto: continuo de mediana corrida con la máscara sin líneas; error ``flux_err_stat`` y
   canales buenos de D2; centro = el pico de Aperture de E1) da el recuperado en cada posición, con línea − sin línea.
   T = mediana de las posiciones de recuperado / inyectado; su error, la SD entre posiciones / √n.
4. q = R sin borrón / R con borrón − 1 en Hα: lo que pesa suponer en Hα el borrón medido en el rojo. Decisión del
   autor (19-12): el error del rendimiento que lee E3 es T ⊕ q (en cuadratura), en lugar del término de la PSF ±10 %
   de la E4 del cubo, porque aquí el modelo de PSF ya no da forma a la línea.

El método es diferencial (con línea − sin línea sobre los mismos datos): el ruido se cancela y T mide la parte
sistemática. No da completitud (la fracción de líneas detectadas a cada S/N): para eso hay que inyectar sobre el ruido,
como la E4 del cubo.

Diferencia con el prototipo, declarada: el prototipo inyectó la línea en el centro de E1 sobre el eje λ del CUBO y
filtró en ese mismo centro sobre el eje de D2, que D2 corrige (−0.06 Å en Hα en los runs del paper). Aquí la línea se
inyecta donde D2 la pone en el centro del filtro (``injection_center_A``). Con los centros del prototipo, las funciones
de aquí lo reproducen.

E3 y G2 leen este rendimiento solo para los métodos de ``h04r_apply_to_methods`` (hoy solo ``aperture``); sin el knob
siguen leyendo a E4, como siempre.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits

from ..config import load_run_config
from ..io import read_json, write_json
from ..paths import RunPaths
from ..spectral import continuum_running_median, resolve_lsf_fwhm_A, standard_line_free_mask
from .stage_h01_detect import BAD_DETECTION_FLAGS, MATCHED_FILTER_ERROR_COLUMN, matched_filter_point
from .stage_x11_calibrate import BAD_CONTINUUM_FLAGS

METHOD = "aperture"
DEFAULT_SNR_GRID = (3.0, 5.0, 10.0, 20.0)
DEFAULT_TEMPLATE_FACTORS = (1.0, 2.0)
#: la ventana del filtro del prototipo (440 canales desde 6290 Å), la misma que la de los pesos del cambio 1
DEFAULT_WINDOW_A = (6290.0, 6840.0)
#: la banda en que se mide q (la del ensayo del 17-12)
HALPHA_BAND_A = (6547.8, 6577.8)
CONTINUUM_WINDOW_A = 80.0
CONTINUUM_MIN_PIXELS = 15
SNR_REFERENCE = 5.0
#: diferencia relativa máxima entre la R de esta etapa en la ventana y la de C2
MAX_RESPONSE_MISMATCH = 1e-6
APPLY_KEY = "h04r_apply_to_methods"
QC_NAME = "stage_h04r_qc.json"
TABLE_NAME = "injection_throughput_response.csv"
ARRAYS_NAME = "stage_h04r_injections.npz"
GAUSS_FWHM_TO_SIGMA = 2.3548200450309493

TABLE_FIELDS = [
    "method", "variant", "template_factor", "snr", "snr_target", "line_flux", "throughput", "throughput_err",
    "throughput_stat_err", "blur_q", "throughput_mean", "sd_between_positions", "n_positions", "source",
]


class ResponseInjectionError(RuntimeError):
    """La E4 con la fuente de R no se puede hacer con lo que hay, o un knob está mal puesto."""


def apply_to_methods(cfg) -> tuple[str, ...]:
    """``h04r_apply_to_methods``: los métodos cuyo rendimiento E3 y G2 toman de esta etapa; () sin el knob.

    Solo ``aperture``: es el único que C2 mide por exposición y divide por R. Otro valor es un error, no un apagado.
    """

    raw = (cfg or {}).get(APPLY_KEY)
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ResponseInjectionError(f"`{APPLY_KEY}` es una lista de métodos (p. ej. [\"aperture\"]), no {raw!r}.")
    out = []
    for m in raw:
        if m != METHOD:
            raise ResponseInjectionError(
                f"`{APPLY_KEY}`: {m!r}; solo `{METHOD}` tiene rendimiento con la fuente de R (C2 por exposición).")
        if m in out:
            raise ResponseInjectionError(f"`{APPLY_KEY}`: {m!r} está dos veces.")
        out.append(m)
    return tuple(out)


# ------------------------------------------------------------------ piezas puras
def line_profile(wave_A, center_A, fwhm_A):
    """Gaussiana de área 1 (por Å) muestreada en ``wave_A``: la línea del prototipo (``inyecta.py``)."""

    sg = float(fwhm_A) / GAUSS_FWHM_TO_SIGMA
    if not np.isfinite(sg) or sg <= 0:
        raise ResponseInjectionError(f"FWHM de la línea no válida: {fwhm_A!r}.")
    w = np.asarray(wave_A, dtype=np.float64)
    return np.exp(-0.5 * ((w - float(center_A)) / sg) ** 2) / (sg * np.sqrt(2 * np.pi))


def window_slice(wave_A, window_A):
    """Los canales contiguos de ``wave_A`` dentro de ``window_A`` (extremos incluidos), como el cambio 1."""

    lo, hi = (float(v) for v in window_A)
    idx = np.flatnonzero((np.asarray(wave_A) >= lo) & (np.asarray(wave_A) <= hi))
    if idx.size < 2:
        raise ResponseInjectionError(f"la ventana {[lo, hi]} no selecciona canales.")
    return slice(int(idx[0]), int(idx[-1]) + 1)


@dataclass(frozen=True)
class FilterReference:
    """El filtro de E1 en la ventana: eje λ y error de D2, canales buenos, máscara del continuo, centro y LSF."""

    wave_A: np.ndarray
    error: np.ndarray
    good: np.ndarray
    continuum_mask: np.ndarray
    center_A: float
    lsf_fwhm_A: float

    def amplitude(self, spectrum, fwhm_A=None):
        """El filtro de E1 sobre un espectro de la ventana (rama del objeto, como ``lee.py`` del prototipo)."""

        x = np.asarray(spectrum, dtype=np.float64)
        mask = standard_line_free_mask(self.wave_A, self.continuum_mask)
        res = x - continuum_running_median(self.wave_A, x, mask, window_A=CONTINUUM_WINDOW_A,
                                           min_pixels=CONTINUUM_MIN_PIXELS)
        fwhm = self.lsf_fwhm_A if fwhm_A is None else float(fwhm_A)
        return matched_filter_point(self.wave_A, res, self.error, self.center_A, fwhm, self.good)[0]


def filter_reference_from_d2(path, window, *, center_A, lsf_fwhm_A, wave_chain_A=None, max_dwave_A=0.5):
    """El ``FilterReference`` de un producto calibrado de D2 (``spec_calibrated_aperture_object.fits``).

    Canales buenos como E1 (error finito y > 0, sin las banderas de detección, flujo finito) y máscara del continuo como
    D2 (flujo finito, sin las banderas del continuo): las mismas del prototipo.
    """

    path = Path(path)
    if not path.exists():
        raise ResponseInjectionError(f"falta {path}: el filtro de E1 se pesa con el error de D2 (D2 corre antes).")
    t = fits.getdata(path, "SPECTRUM")
    if MATCHED_FILTER_ERROR_COLUMN not in t.columns.names:
        raise ResponseInjectionError(f"{path.name} no trae `{MATCHED_FILTER_ERROR_COLUMN}`.")
    w0 = np.asarray(t["wave_A"], dtype=np.float64)
    e0 = np.asarray(t[MATCHED_FILTER_ERROR_COLUMN], dtype=np.float64)
    f0 = np.asarray(t["flux"], dtype=np.float64)
    fl = np.asarray(t["flags"], dtype=np.int64)
    if wave_chain_A is not None:
        wc = np.asarray(wave_chain_A, dtype=np.float64)
        if wc.size != w0.size:
            raise ResponseInjectionError(f"{path.name}: {w0.size} canales; la cadena tiene {wc.size}.")
        dw = float(np.max(np.abs(w0 - wc)))
        if not dw <= float(max_dwave_A):
            raise ResponseInjectionError(f"{path.name} se separa {dw:.3f} Å del eje de la cadena.")
    good = np.isfinite(e0) & (e0 > 0) & ((fl & BAD_DETECTION_FLAGS) == 0) & np.isfinite(f0)
    bm = np.isfinite(f0) & ((fl & BAD_CONTINUUM_FLAGS) == 0)
    k = window
    return FilterReference(wave_A=w0[k], error=e0[k], good=good[k], continuum_mask=bm[k], center_A=float(center_A),
                           lsf_fwhm_A=float(lsf_fwhm_A))


def e1_line_center(path, method=METHOD):
    """El pico del filtro de anchura LSF de ``method`` en la tabla de E1 (``peak_wave_lsf1_A``), en el eje de D2."""

    path = Path(path)
    if not path.exists():
        raise ResponseInjectionError(f"falta {path}: el centro de la línea es el pico de E1 (E1 corre antes).")
    with path.open(encoding="utf-8") as fh:
        filas = [r for r in csv.DictReader(fh) if r.get("method") == method]
    if len(filas) != 1:
        raise ResponseInjectionError(f"{path.name}: {len(filas)} filas de {method!r}; se esperaba una.")
    v = float(filas[0]["peak_wave_lsf1_A"])
    if not np.isfinite(v):
        raise ResponseInjectionError(f"{path.name}: `peak_wave_lsf1_A` de {method!r} no es finito.")
    return v


def injection_center(center_A, wave_d2_A, wave_cube_A):
    """El λ del CUBO que D2 lleva a ``center_A``: D2 corrige el eje (``WLCORR``), el cubo no."""

    w0, wc = np.asarray(wave_d2_A, dtype=np.float64), np.asarray(wave_cube_A, dtype=np.float64)
    if not (np.all(np.diff(w0) > 0) and w0[0] <= center_A <= w0[-1]):
        raise ResponseInjectionError(f"el centro {center_A} Å no cae dentro del eje de D2 de la ventana.")
    return float(np.interp(float(center_A), w0, wc))


def inject_exposure(prep, cube, wave, model_doc, exposure_id, geo, *, aperture, window, levels, line_fwhm_A,
                    injection_center_A, annulus_bkg_px, aperture_correction="auto", stamp_half_px=None):
    """Una exposición, en la ventana: la base, las líneas inyectadas y R con la fuente ensanchada y sin ensanchar.

    ``levels`` es ``{factor: [flujo de línea, ...]}`` (en unidades del cubo × Å) y ``line_fwhm_A`` ``{factor: FWHM}``.
    Devuelve ``base`` = f0 · apcorr_normrad [n_controles, nw], ``dif`` = ``{(factor, flujo): (f1 − f0) · apcorr_normrad}``,
    ``RB`` y ``RS`` [n_controles, nw] (la R de la ventana con la fuente ensanchada y sin ensanchar, como C2) y
    ``apcorr_normrad``. Todo con la convención de ``prototipo/inyecta.py``.
    """

    from .. import response as RS
    from . import stage_x01_perexp as PX
    from ..extraction.aperture import aperture_label

    etiqueta = aperture_label(aperture)
    kw = dict(companion_yx=geo.companion_window_yx, star_yx=geo.primary_window_yx,
              controls_yx={etiqueta: geo.controls_window_yx[etiqueta]}, apertures=[aperture],
              annulus_bkg_px=annulus_bkg_px, aperture_correction=aperture_correction)
    if stamp_half_px is not None:
        kw["stamp_half_px"] = int(stamp_half_px)
    cw = np.asarray(cube[window], dtype=np.float64)
    ww = np.asarray(wave, dtype=np.float64)[window]
    base = PX.measure_exposure(cw, ww, model_doc, **kw)[etiqueta]
    f0 = np.asarray(base["ctrl_raw"], dtype=np.float64)

    oy, ox = geo.offset_yx
    centro = (prep.center_int_chain_yx[0] + int(oy), prep.center_int_chain_yx[1] + int(ox))
    stamps = RS.clean_primary_stamps(cw, ww, centro, prep.star_in_stamp_yx, prep.cleaning)
    ref_w = replace(prep.reference, norm=np.asarray(prep.reference.norm)[window],
                    valid=np.asarray(prep.reference.valid)[window])
    fuente_b = RS.source_images(stamps, prep.kernels.kernel(exposure_id), prep.angle, prep.fr, ref_w)
    fuente_s = RS.source_images(stamps, None, prep.angle, prep.fr, ref_w)
    del stamps
    S = np.asarray(prep.amplitude, dtype=np.float64)[window]
    valid = np.asarray(ref_w.valid, dtype=bool)

    def con(fuente, amp):
        return PX.measure_with_source(cw, ww, model_doc, source=fuente, source_di_yx=prep.di, amplitude=amp,
                                      **kw)[etiqueta]

    mb = con(fuente_b, S)
    a25 = np.asarray(mb["apcorr_normrad"], dtype=np.float64)
    ms = con(fuente_s, S)
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = np.where(valid[None, :], (mb["with_source"] - f0) * a25 / S, np.nan)
        rs = np.where(valid[None, :], (ms["with_source"] - f0) * a25 / S, np.nan)
    dif = {}
    for factor, flujos in levels.items():
        g = line_profile(ww, injection_center_A, line_fwhm_A[factor])
        for L in flujos:
            f1 = con(fuente_b, float(L) * g)["with_source"]
            dif[(float(factor), float(L))] = (f1 - f0) * a25
    return {"base": f0 * a25, "dif": dif, "RB": rb, "RS": rs, "apcorr_normrad": a25}


def _combine(stack, weights):
    from .stage_x01_perexp import combine_weighted

    return combine_weighted(stack, weights)


def throughput_from_injections(per_exposure, weights, response, filt, levels, *, line_fwhm_A, band_mask=None):
    """T(S/N) por factor de plantilla, de las inyecciones de cada exposición (``lee.py`` del prototipo).

    ``per_exposure`` es la lista de lo que da ``inject_exposure`` (en el orden de ``weights``); ``response`` la R de C2
    en la ventana. Por factor: la base y cada nivel se combinan con los pesos y se dividen por R; recuperado en cada
    posición = filtro(con línea) − filtro(sin línea); T = mediana de recuperado / inyectado, su error la SD entre
    posiciones / √n, y S/N = flujo / SD del filtro sin línea entre posiciones. Con ``band_mask``, q = mediana en la banda
    de R sin borrón / con borrón − 1, combinadas igual que la R de C2 (media pesada, mediana de los controles).
    """

    w = np.asarray(weights, dtype=np.float64)
    R = np.asarray(response, dtype=np.float64)
    base = _combine([p["base"] for p in per_exposure], w) / R[None, :]
    out = {"by_factor": {}, "per_position": {}}
    for factor, flujos in levels.items():
        fwhm = float(line_fwhm_A[factor])
        h0 = np.array([filt.amplitude(x, fwhm) for x in base])
        sd = float(np.std(h0, ddof=1))
        if not (np.isfinite(sd) and sd > 0):
            raise ResponseInjectionError(f"factor {factor:g}: la SD del filtro sin línea entre posiciones es {sd!r}.")
        filas = []
        for L in flujos:
            con = _combine([p["base"] + p["dif"][(float(factor), float(L))] for p in per_exposure], w) / R[None, :]
            t = (np.array([filt.amplitude(x, fwhm) for x in con]) - h0) / float(L)
            n = int(np.sum(np.isfinite(t)))
            filas.append({
                "line_flux": float(L),
                "snr": float(L) / sd,
                "throughput": float(np.nanmedian(t)),
                "throughput_mean": float(np.nanmean(t)),
                "throughput_stat_err": float(np.nanstd(t, ddof=1) / np.sqrt(n)),
                "sd_between_positions": float(np.nanstd(t, ddof=1)),
                "n_positions": n,
            })
            out["per_position"][(float(factor), float(L))] = t
        out["by_factor"][float(factor)] = {"filter_sd_without_line": sd, "rows": filas}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rb = np.nanmedian(_combine([p["RB"] for p in per_exposure], w), axis=0)
        rs = np.nanmedian(_combine([p["RS"] for p in per_exposure], w), axis=0)
    out["response_blurred"] = rb
    out["response_unblurred"] = rs
    if band_mask is not None:
        b = np.asarray(band_mask, dtype=bool)
        rbh, rsh = float(np.nanmedian(rb[b])), float(np.nanmedian(rs[b]))
        out["blur"] = {"response_blurred_in_band": rbh, "response_unblurred_in_band": rsh, "q": rsh / rbh - 1.0}
    return out


def combined_error(throughput, stat_err, q):
    """El error que lee E3 (decisión del autor, 19-12): T ⊕ q, en cuadratura."""

    return float(np.hypot(float(stat_err), abs(float(q)) * float(throughput)))


def interpolate_at(rows, snr):
    """T y su error al S/N ``snr`` sobre las filas de un factor (lineal en S/N; constante fuera, como E3)."""

    rows = sorted(rows, key=lambda r: r["snr"])
    xs = np.array([r["snr"] for r in rows])
    t = np.array([r["throughput"] for r in rows])
    e = np.array([r["throughput_err"] for r in rows])
    return float(np.interp(float(snr), xs, t)), float(np.interp(float(snr), xs, e))


# ------------------------------------------------------------------ la etapa
def stage_h04r_paths(run_id, project_root=None):
    root = Path(project_root or Path.cwd()).resolve()
    paths = RunPaths.from_project_root(run_id, root)
    st = paths.stage_dir
    return {
        "paths": paths,
        "c2_qc_json": st / "spec_aperture_qc.json",
        "c2_response_npz": st / "spec_aperture_response.npz",
        "c2_controls_npz": st / "spec_aperture_controls.npz",
        "d2_aperture_fits": st / "spec_calibrated_aperture_object.fits",
        "e1_table_csv": paths.table_dir / "halpha_detection_by_method.csv",
        "stage00q_qc_json": st / "stage00q_qc.json",
        "qc_json": st / QC_NAME,
        "arrays_npz": st / ARRAYS_NAME,
        "table_csv": paths.table_dir / TABLE_NAME,
    }


def stage_h04r_config_from_run(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    run_config = load_run_config(run_id, project_root=project_root, allow_run_id_mismatch=allow_run_id_mismatch)
    cfg = dict(run_config.config)
    if overrides:
        cfg.update(overrides)
    cfg["run_id"] = run_config.run_id
    cfg["project_root"] = str(run_config.paths.project_root)
    return cfg


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _floats(value, default, name):
    vals = [float(v) for v in (value if value is not None else default)]
    if not vals or not all(np.isfinite(v) and v > 0 for v in vals):
        raise ResponseInjectionError(f"`{name}` tiene que ser una lista de números positivos, no {value!r}.")
    return vals


@dataclass
class StageH04rProduct:
    qc: dict
    rows: list
    arrays: dict


def compute_stage_h04r_products(cfg, paths=None) -> StageH04rProduct:
    """La E4 con la fuente de R sobre un run con C2 por exposición y la respuesta, D2 y E1 ya corridos."""

    from ..extraction.aperture import aperture_label, default_apertures
    from ..observations import resolve_observation_plan
    from . import stage_x01_aperture as X1
    from . import stage_x01_perexp as PX
    from .stage_e01_perobs import load_aligned_exposure
    from .stage_e01b_perobs_subtract import models_by_exposure

    cfg = dict(cfg)
    root = Path(cfg.get("project_root") or Path.cwd()).resolve()
    paths = stage_h04r_paths(cfg["run_id"], root) if paths is None else paths
    xpaths = X1.stage_x01_paths(cfg["run_id"], root)
    applies = apply_to_methods(cfg)

    # --- lo que C2 hizo: por exposición, con la respuesta
    if not Path(paths["c2_qc_json"]).exists():
        raise ResponseInjectionError(f"falta {paths['c2_qc_json']}: C2 no ha corrido.")
    ext = (read_json(paths["c2_qc_json"]) or {}).get("extraction") or {}
    if ext.get("mode") != "per_exposure" or not isinstance(ext.get("response_division"), dict):
        raise ResponseInjectionError(
            "C2 no corrió por exposición con la respuesta (`x01_extraction = per_exposure`, `x01_perexp_response`): "
            "sin R no hay rendimiento que medir con su fuente.")
    if not PX.response_enabled(cfg) or PX.extraction_mode(cfg) != "per_exposure":
        raise ResponseInjectionError("el config del run ya no pide C2 por exposición con la respuesta: no es el de C2.")
    if not Path(paths["c2_response_npz"]).exists():
        raise ResponseInjectionError(f"falta {paths['c2_response_npz']}, el producto de R de C2.")
    with np.load(paths["c2_response_npz"], allow_pickle=False) as z:
        c2 = {k: z[k] for k in z.files}
    apertures = list(cfg.get("x01_apertures") or default_apertures())
    caja = next((a for a in apertures if aperture_label(a) == "box3"), None)
    if caja is None:
        raise ResponseInjectionError("C2 no midió la caja de 3 px (`box3`), la de `spec_aperture_object.fits`.")
    etiqueta = aperture_label(caja)
    for k in (f"{etiqueta}_response", f"{etiqueta}_response_unsanitized", "weights", "exposures", "kernels_px",
              "wave_A"):
        if k not in c2:
            raise ResponseInjectionError(f"{Path(paths['c2_response_npz']).name} no trae `{k}`.")

    # --- el marco de C2, reconstruido con su código
    _cube, wave_chain, *_r = X1._load_residual_cube(xpaths, cfg)
    chain_shape = _cube.shape[1:]
    del _cube, _r
    wave_chain = np.asarray(wave_chain, dtype=np.float64)
    if wave_chain.size != c2["wave_A"].size or float(np.max(np.abs(wave_chain - c2["wave_A"]))) > 0:
        raise ResponseInjectionError("el eje λ de la cadena no es el del producto de R de C2.")
    st = paths["paths"].stage_dir
    modelos = models_by_exposure(read_json(st / "psf_model_mixture.json"))
    plan_cache = st / "observation_plan.json"
    obs = resolve_observation_plan(cfg["run_id"], project_root=cfg.get("project_root"),
                                   plan_json=plan_cache if plan_cache.exists() else None)
    usadas, _fuera = PX._exposures_to_use(obs, cfg)
    ids = [e.exposure_id for e in usadas]
    if ids != [str(x) for x in c2["exposures"]]:
        raise ResponseInjectionError("las exposiciones que usaría C2 hoy no son las de su producto de R.")
    geo, positions_path = PX._geometry(xpaths, cfg, obs.plan, chain_shape)
    annulus = [float(v) for v in (list(cfg.get("x01_annulus_bkg_px", [8.0, 14.0, 30.0])) + [30.0])[:3]]
    correction = cfg.get("x01_aperture_correction", "auto")
    n_jobs = max(1, int(cfg.get("h04r_max_workers", cfg.get("x01_perexp_max_workers", PX.DEFAULT_MAX_WORKERS))))
    prep = PX.prepare_response(cfg, xpaths, obs.plan, geo, usadas, read_json(positions_path), wave_chain,
                               max_workers=n_jobs)
    nucleos = np.asarray([prep.kernels.kernel(i) for i in ids], dtype=np.float64)
    nucleos_iguales = bool(np.array_equal(nucleos, np.asarray(c2["kernels_px"], dtype=np.float64)))

    # --- el filtro de E1
    k = window_slice(wave_chain, cfg.get("h04r_window_A") or DEFAULT_WINDOW_A)
    qc00 = read_json(paths["stage00q_qc_json"]) if Path(paths["stage00q_qc_json"]).exists() else {}
    lsf, lsf_src = resolve_lsf_fwhm_A(qc00, cfg)
    if cfg.get("h04r_line_center_A") is not None:
        centro, centro_src = float(cfg["h04r_line_center_A"]), "config.h04r_line_center_A"
    else:
        centro, centro_src = e1_line_center(paths["e1_table_csv"]), f"{paths['e1_table_csv']} (peak_wave_lsf1_A)"
    filt = filter_reference_from_d2(paths["d2_aperture_fits"], k, center_A=centro, lsf_fwhm_A=lsf,
                                    wave_chain_A=wave_chain)
    centro_cubo = injection_center(centro, filt.wave_A, wave_chain[k])
    factores = _floats(cfg.get("h04r_template_width_factors"), DEFAULT_TEMPLATE_FACTORS, "h04r_template_width_factors")
    zs = _floats(cfg.get("h04r_snr_grid"), DEFAULT_SNR_GRID, "h04r_snr_grid")
    fwhm = {f: lsf * f for f in factores}

    # Los niveles: z veces la SD del filtro sobre los controles de C2 (ya ÷ R). El S/N que se publica es el medido
    # después sobre la base de las inyecciones (`throughput_from_injections`), como el «real» del prototipo.
    if not Path(paths["c2_controls_npz"]).exists():
        raise ResponseInjectionError(f"falta {paths['c2_controls_npz']}.")
    with np.load(paths["c2_controls_npz"], allow_pickle=False) as z:
        ctrl_c2 = np.asarray(z["control_spectra"], dtype=np.float64)[:, k]
    sd_ref = {f: float(np.std([filt.amplitude(c, fwhm[f]) for c in ctrl_c2], ddof=1)) for f in factores}
    malos = {f: v for f, v in sd_ref.items() if not (np.isfinite(v) and v > 0)}
    if malos:
        raise ResponseInjectionError(
            f"la SD del filtro sobre los controles de C2 no es positiva ({malos}): no hay escala para los niveles.")
    levels = {f: [z_ * sd_ref[f] for z_ in zs] for f in factores}

    def una(e):
        cube, _s, wave = load_aligned_exposure(e, obs.plan)
        del _s
        wave = np.asarray(wave, dtype=np.float64)
        if wave.size != wave_chain.size or float(np.max(np.abs(wave - wave_chain))) > PX.MAX_DWAVE_EXPOSURE_A:
            raise ResponseInjectionError(f"{e.exposure_id}: su eje λ no es el de la cadena.")
        return inject_exposure(prep, cube, wave, modelos[e.exposure_id], e.exposure_id, geo, aperture=caja,
                               window=k, levels=levels, line_fwhm_A=fwhm, injection_center_A=centro_cubo,
                               annulus_bkg_px=annulus, aperture_correction=correction)

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        por_exp = list(pool.map(una, usadas))

    w = PX.normalise(np.asarray(c2["weights"], dtype=np.float64))
    R = np.asarray(c2[f"{etiqueta}_response"], dtype=np.float64)[k]
    r_sin = np.asarray(c2[f"{etiqueta}_response_unsanitized"], dtype=np.float64)[k]
    banda_q = [float(v) for v in (cfg.get("h04r_blur_band_A") or HALPHA_BAND_A)]
    banda = (filt.wave_A >= banda_q[0]) & (filt.wave_A <= banda_q[1])
    if not np.any(banda):
        raise ResponseInjectionError(f"`h04r_blur_band_A` = {banda_q} no tiene canales en la ventana: no hay q.")
    res = throughput_from_injections(por_exp, w, R, filt, levels, line_fwhm_A=fwhm, band_mask=banda)
    if not np.isfinite(res["blur"]["q"]):
        raise ResponseInjectionError(f"q no es finito en {banda_q} Å: R con o sin borrón no vale ahí.")

    # --- comprobaciones
    with np.errstate(invalid="ignore", divide="ignore"):
        dif_r = float(np.nanmax(np.abs(res["response_blurred"] - r_sin) / np.abs(r_sin)))
    v1 = bool(dif_r <= MAX_RESPONSE_MISMATCH and np.array_equal(np.isnan(res["response_blurred"]), np.isnan(r_sin)))
    rellenos_en_ventana = int(np.sum(np.isfinite(R) & ~np.isfinite(r_sin)))
    finitos = all(np.all(np.isfinite(p["base"])) and all(np.all(np.isfinite(d)) for d in p["dif"].values())
                  for p in por_exp)
    n_ctrl = {int(p["base"].shape[0]) for p in por_exp}
    v3 = bool(finitos and len(n_ctrl) == 1 and len(por_exp) == len(ids) and np.all(np.isfinite(R)))
    status = "pass" if (v1 and nucleos_iguales and v3) else "fail"
    q = res["blur"]["q"]

    filas = []
    by_factor = {}
    for f in factores:
        bf = res["by_factor"][float(f)]
        filas_f = []
        for z_, r in zip(zs, bf["rows"]):
            fila = {
                "method": METHOD,
                "variant": "nominal",
                "template_factor": float(f),
                "snr": r["snr"],
                "snr_target": float(z_),
                "line_flux": r["line_flux"],
                "throughput": r["throughput"],
                "throughput_err": combined_error(r["throughput"], r["throughput_stat_err"], q),
                "throughput_stat_err": r["throughput_stat_err"],
                "blur_q": float(q),
                "throughput_mean": r["throughput_mean"],
                "sd_between_positions": r["sd_between_positions"],
                "n_positions": r["n_positions"],
                "source": "E4r: la fuente de R (primaria ⊗ borrón), ÷ R de C2, filtro de E1",
            }
            filas.append(fila)
            filas_f.append(fila)
        by_factor[f"{f:g}"] = {"filter_sd_without_line": bf["filter_sd_without_line"],
                               "filter_sd_reference_c2": sd_ref[f], "line_fwhm_A": fwhm[f],
                               "rows": [{kk: v for kk, v in fl.items() if kk not in ("method", "variant", "source")}
                                        for fl in filas_f]}
    t5, e5 = interpolate_at([fl for fl in filas if fl["template_factor"] == 1.0] or filas, SNR_REFERENCE)
    qc = {
        "stage": "h04r_response_injection",
        "run_id": str(cfg["run_id"]),
        "status": status,
        "method": METHOD,
        "aperture": etiqueta,
        "applies_to_methods": list(applies),
        "decision": ("re-corrida final, decisión 2 (opción A, 18-12): la línea con la misma fuente que R; error de T "
                     "para E3 = T ⊕ q (autor, 19-12)"),
        "what": ("en cada exposición de C2, la fuente de R con una línea gaussiana en las posiciones de control, con y sin "
                 "la línea; combinadas con los pesos del compañero de C2, ÷ R de C2, filtro de E1; T = mediana de "
                 "recuperado / inyectado"),
        "inputs": {
            "c2_response_npz": str(paths["c2_response_npz"]),
            "c2_response_npz_sha256": _sha256(paths["c2_response_npz"]),
            "d2_aperture": str(paths["d2_aperture_fits"]),
            "d2_aperture_sha256": _sha256(paths["d2_aperture_fits"]),
            "line_center_from": centro_src,
            "e1_table_sha256": (_sha256(paths["e1_table_csv"]) if Path(paths["e1_table_csv"]).exists() else None),
        },
        "line": {
            "center_A": centro,
            "injection_center_cube_A": centro_cubo,
            "lsf_fwhm_A": lsf,
            "lsf_from": lsf_src,
            "template_width_factors": factores,
            "snr_grid": zs,
        },
        "window_A": [float(wave_chain[k][0]), float(wave_chain[k][-1])],
        "n_channels_window": int(wave_chain[k].size),
        "n_exposures": len(ids),
        "n_positions": int(next(iter(n_ctrl))) if len(n_ctrl) == 1 else sorted(n_ctrl),
        "by_template_factor": by_factor,
        "blur": {**res["blur"], "band_A": banda_q},
        "throughput": {
            "per_method_at_snr5": {METHOD: {"throughput": t5, "err": e5, "n": len(ids)}},
            "error": "T ⊕ q: SD entre posiciones / √n y q · T en cuadratura (sin el término de la PSF ±10 % de E4)",
        },
        "checks": {
            "v1_response_is_c2": {"ok": v1, "max_rel_diff": dif_r, "tolerance": MAX_RESPONSE_MISMATCH,
                                  "filled_channels_in_window": rellenos_en_ventana},
            "v2_kernels_are_c2": {"ok": nucleos_iguales},
            "v3_complete": {"ok": v3, "n_exposures": len(por_exp), "all_finite": bool(finitos)},
        },
        "differential": ("con línea − sin línea sobre los mismos datos: el ruido se cancela y T es la parte sistemática; "
                         "no da completitud"),
        "prototype": "~/muse_noche_20261218_e4_nueva (T(5) 0.9978 y 0.9964); aquí la línea va donde D2 la centra",
    }
    arrays = {
        "wave_A": wave_chain[k],
        "response_c2": R,
        "response_blurred": res["response_blurred"],
        "response_unblurred": res["response_unblurred"],
        "exposures": np.asarray(ids),
        "weights": w,
    }
    for (f, L), t in res["per_position"].items():
        arrays[f"t_factor{f:g}_flux{L:.6g}"] = t
    return StageH04rProduct(qc=qc, rows=filas, arrays=arrays)


def write_stage_h04r_products(product: StageH04rProduct, paths):
    paths["paths"].ensure_base_dirs()
    with open(paths["table_csv"], "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        wr.writeheader()
        for r in product.rows:
            wr.writerow({k: r[k] for k in TABLE_FIELDS})
    np.savez(paths["arrays_npz"], **product.arrays)
    qc = dict(product.qc)
    qc["products"] = {"table": str(paths["table_csv"]), "arrays": str(paths["arrays_npz"])}
    write_json(paths["qc_json"], qc)
    return qc


def run_stage_h04r(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    cfg = stage_h04r_config_from_run(run_id, project_root=project_root, overrides=overrides,
                                     allow_run_id_mismatch=allow_run_id_mismatch)
    paths = stage_h04r_paths(cfg["run_id"], cfg.get("project_root"))
    product = compute_stage_h04r_products(cfg, paths)
    qc = write_stage_h04r_products(product, paths)
    return {"config": cfg, "paths": paths, "qc": qc}


def load_response_throughput(paths, method=METHOD):
    """Para E3 y G2: las filas de esta etapa y su QC, si pasó. Si no, error (nunca la E4 de siempre en silencio)."""

    qc_path, tabla = Path(paths["qc_json"]), Path(paths["table_csv"])
    if not qc_path.exists() or not tabla.exists():
        raise ResponseInjectionError(
            f"`{APPLY_KEY}` pide el rendimiento con la fuente de R y falta {qc_path.name} o {tabla.name}: corre E4r.")
    qc = read_json(qc_path)
    if qc.get("status") != "pass":
        raise ResponseInjectionError(f"{qc_path.name}: status {qc.get('status')!r}; sus comprobaciones no pasan.")
    if method not in (qc.get("applies_to_methods") or []):
        raise ResponseInjectionError(
            f"{qc_path.name} no se hizo para {method!r} (`applies_to_methods` = {qc.get('applies_to_methods')}).")
    with tabla.open(encoding="utf-8") as fh:
        filas = [r for r in csv.DictReader(fh) if r.get("method") == method]
    if not filas:
        raise ResponseInjectionError(f"{tabla.name} no tiene filas de {method!r}.")
    return filas, qc


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stage_h04r_response_injection.py",
                                     description="Stage E4r: el rendimiento de Hα con la fuente de R.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--allow-run-id-mismatch", action="store_true")
    args = parser.parse_args(argv)
    out = run_stage_h04r(args.run_id, project_root=args.project_root,
                         allow_run_id_mismatch=args.allow_run_id_mismatch)
    print(out["paths"]["qc_json"])


__all__ = [
    "APPLY_KEY",
    "DEFAULT_SNR_GRID",
    "DEFAULT_TEMPLATE_FACTORS",
    "DEFAULT_WINDOW_A",
    "FilterReference",
    "HALPHA_BAND_A",
    "ResponseInjectionError",
    "StageH04rProduct",
    "apply_to_methods",
    "combined_error",
    "compute_stage_h04r_products",
    "e1_line_center",
    "filter_reference_from_d2",
    "inject_exposure",
    "injection_center",
    "interpolate_at",
    "line_profile",
    "load_response_throughput",
    "main",
    "run_stage_h04r",
    "stage_h04r_config_from_run",
    "stage_h04r_paths",
    "throughput_from_injections",
    "window_slice",
    "write_stage_h04r_products",
]


if __name__ == "__main__":
    main()
