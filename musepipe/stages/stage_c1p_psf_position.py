"""Stage C1p: la posición del compañero con la PSF de MUSE (cambio 7 de la re-corrida final).

B3 (`stage01c_localize`) colapsa la banda del compañero (8800–9350 Å en los dos objetos), resta la mediana azimutal del
halo de la primaria y ajusta una gaussiana circular + constante en un sello de 9×9 px. Lo hace así porque corre ANTES de
C1: C1 necesita la posición para enmascarar al compañero. C1p corre DESPUÉS de C1 y rehace la MISMA imagen residual con
las funciones de B3 (comprobando que B3 vuelve a dar la posición de su QC: el ancla), y ajusta ahí la PSF de C1
(`psf_model.json`: la de UNA fuente puntual, también en la binaria) + constante en el mismo sello. Solo cambia el
perfil: el sello, el fondo y el punto de partida son los de B3.

La plantilla es la PSF de C1 normalizada a suma 1 en cada λ, cada 50 Å en la banda (centros desde el borde + 25 Å), y
promediada; se muestrea en una rejilla de ±15 px con paso 0.05 px y se interpola con splines cúbicos. Es el prototipo
del 25-11 (`~/muse_sesion_20261125/posicion_psf/sonda_posicion.py`, variante P4) sin cambios en la cuenta.

Escribe `stage_c1p_psf_position_qc.json`: una COPIA de `stage01c_qc.json` con `companion.pos_yx`, `pos_xy` y `err_px`
del ajuste (la de B3 se queda en `pos_yx_b3`/`err_px_b3`) y el bloque `position_refinement`. Las etapas posteriores a C1
la leen con `companion_position_from = "psf"` (`musepipe/positions.py`); sin el knob, nada cambia. No se recalculan la
astrometría (separación y PA), los centroides cromáticos, la fuente de campo ni la primaria: son de B3 y se declaran.

Medido en los runs del paper (prototipo): |Δ| = 0.017 px (42B b) y 0.022 px (12 b) respecto de B3; en flujo, ≤ 0.02 %
(PSF fitting) y ≤ 0.008 % (caja 3×3). uso: python -m musepipe.stages.stage_c1p_psf_position --run-id <run>
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .. import psf as P
from ..io import read_json, write_json
from ..positions import B3_QC_NAME, PSF_QC_NAME
from . import stage01c_localize as b3

STAGE = "C1p_psf_position"
SPEC = "docs/spec_C1p_codex_psf_position.md"
TEMPLATE_HALF_SIZE_PX = 15.0
TEMPLATE_STEP_PX = 0.05
TEMPLATE_STEP_A = 50.0
ANCHOR_TOL_PX = 1e-6
BACKGROUNDS = ("constant", "plane")
FLUX_DISK_RADIUS_PX = 12.0
NOT_UPDATED = ("primary", "field_source", "astrometry", "chromatic", "psf", "legacy_check")


class PsfPositionError(RuntimeError):
    """C1p no puede dar una posición en la que confiar."""


@dataclass(frozen=True)
class PsfTemplate:
    """La PSF de C1 promediada en la banda, por px², en una rejilla fina centrada en 0."""

    image: np.ndarray
    half_size_px: float = TEMPLATE_HALF_SIZE_PX
    step_px: float = TEMPLATE_STEP_PX
    wavelengths_A: tuple = ()

    def evaluate(self, dy, dx):
        dy = np.asarray(dy, dtype=float)
        dx = np.asarray(dx, dtype=float)
        coords = [(dy + self.half_size_px) / self.step_px, (dx + self.half_size_px) / self.step_px]
        return map_coordinates(self.image, coords, order=3, mode="constant", cval=0.0)


def psf_template(model_doc, band_A, *, half_size_px=TEMPLATE_HALF_SIZE_PX, step_px=TEMPLATE_STEP_PX,
                 step_A=TEMPLATE_STEP_A) -> PsfTemplate:
    """La PSF de ``model_doc`` normalizada a suma 1 en cada λ de la banda y promediada (por px²)."""

    lo, hi = float(band_A[0]), float(band_A[1])
    if not hi > lo:
        raise PsfPositionError(f"banda sin anchura: {band_A!r}")
    grid = np.arange(-half_size_px, half_size_px + step_px / 2, step_px)
    DY, DX = np.meshgrid(grid, grid, indexing="ij")
    waves = np.arange(lo + step_A / 2, hi, step_A)
    if waves.size == 0:
        raise PsfPositionError(f"la banda {band_A!r} no tiene ningún λ con paso {step_A} Å")
    images = []
    for w in waves:
        im = P.evaluate_psf_model(model_doc, float(w), DY, DX)
        images.append(im / np.sum(im))
    image = np.mean(images, axis=0) / step_px**2
    return PsfTemplate(image=image, half_size_px=float(half_size_px), step_px=float(step_px),
                       wavelengths_A=tuple(float(w) for w in waves))


def fit_psf_position(image, start_yx, template: PsfTemplate, *, stamp_half_size=4, background="constant"):
    """Ajusta fondo + amplitud × PSF(y − y0, x − x0) en el sello cuadrado de semilado ``stamp_half_size`` px.

    El sello se centra en ``start_yx`` redondeado, como el de B3. Con ``background = "plane"`` el fondo lleva además
    un gradiente. Devuelve la posición, sus errores (de la jacobiana, escalada con la varianza del residuo), la
    amplitud, el fondo y el diagnóstico del ajuste.
    """

    if background not in BACKGROUNDS:
        raise PsfPositionError(f"`background` es {' o '.join(BACKGROUNDS)}, no {background!r}.")
    yc, xc = int(round(start_yx[0])), int(round(start_yx[1]))
    s = int(stamp_half_size)
    if s < 1:
        raise PsfPositionError(f"el semilado del sello tiene que ser ≥ 1, no {stamp_half_size!r}")
    if yc - s < 0 or xc - s < 0 or yc + s + 1 > image.shape[0] or xc + s + 1 > image.shape[1]:
        raise PsfPositionError(f"el sello de semilado {s} en {(yc, xc)} se sale de la imagen {image.shape}")
    sl = (slice(yc - s, yc + s + 1), slice(xc - s, xc + s + 1))
    stamp = np.asarray(image[sl], dtype=float)
    yy, xx = np.mgrid[sl].astype(float)
    ok = np.isfinite(stamp)
    if ok.sum() < 8:
        raise PsfPositionError(f"el sello tiene {int(ok.sum())} píxeles finitos")
    plane = background == "plane"
    bg0 = float(np.nanmedian(stamp))
    amp0 = float(np.nanmax(stamp) - bg0)

    def model(p):
        bg, amp, y, x = p[:4]
        m = bg + amp * template.evaluate(yy - y, xx - x)
        if plane:
            m = m + p[4] * (yy - yc) + p[5] * (xx - xc)
        return m

    x0 = [bg0, amp0 / max(template.evaluate(np.zeros(1), np.zeros(1))[0], 1e-12), float(start_yx[0]), float(start_yx[1])]
    if plane:
        x0 += [0.0, 0.0]
    fit = least_squares(lambda p: (model(p) - stamp)[ok], x0=x0, max_nfev=2000)
    resid = (model(fit.x) - stamp)[ok]
    s2 = float(np.sum(resid**2) / max(resid.size - len(x0), 1))
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * s2
        ey, ex = float(np.sqrt(cov[2, 2])), float(np.sqrt(cov[3, 3]))
    except np.linalg.LinAlgError:
        ey = ex = float("nan")
    return {
        "y": float(fit.x[2]), "x": float(fit.x[3]), "ey": ey, "ex": ex,
        "amplitude": float(fit.x[1]), "background_level": float(fit.x[0]),
        "background_gradient_yx": [float(fit.x[4]), float(fit.x[5])] if plane else None,
        "chi2_red_rel": s2, "n_pixels": int(resid.size), "nfev": int(fit.nfev),
        "status": int(fit.status), "success": bool(fit.success),
    }


def flux_effect(template: PsfTemplate, d_yx, *, disk_radius_px=FLUX_DISK_RADIUS_PX):
    """Lo que un desplazamiento ``d_yx`` (posición usada − verdadera) haría al flujo, en %.

    (i) PSF fitting a posición fija (amplitud + constante en un disco), (ii) caja de 3×3. Solo orienta: no entra en
    ninguna cuenta de la cadena.
    """

    g = np.arange(-20, 21, dtype=float)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    truth = template.evaluate(yy - d_yx[0], xx - d_yx[1])
    used = template.evaluate(yy, xx)
    disk = np.hypot(yy, xx) <= float(disk_radius_px)
    A = np.column_stack([used[disk], np.ones(disk.sum())])
    amp = np.linalg.lstsq(A, truth[disk], rcond=None)[0][0]
    box = (np.abs(yy) <= 1) & (np.abs(xx) <= 1)
    return {"psffit_pct": float(100 * (amp - 1)), "box3x3_pct": float(100 * (truth[box].sum() / used[box].sum() - 1))}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage_c1p_paths(run_id, project_root=None):
    p = b3.stage01c_paths(run_id, project_root=project_root)
    st = p["paths"].stage_dir
    p.update({
        "b3_qc_json": st / B3_QC_NAME,
        "psf_model_json": st / "psf_model.json",
        "qc_json": st / PSF_QC_NAME,
    })
    return p


def stage_c1p_config_from_run(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    """La config de B3 (con sus valores por defecto: C1p rehace su imagen) más los knobs de C1p."""

    cfg = b3.stage01c_config_from_run(run_id, project_root=project_root, overrides=overrides,
                                      allow_run_id_mismatch=allow_run_id_mismatch)
    cfg.setdefault("c1p_stamp_half_size_px", int(cfg["stage01c_centroid_stamp_half_size"]))
    cfg.setdefault("c1p_background", "constant")
    cfg.setdefault("c1p_max_shift_px", 0.5)
    return cfg


def b3_residual_image(cfg, paths, b3_qc):
    """La imagen en que B3 localizó al compañero, rehecha con sus funciones; y el ancla."""

    cube_path, input_source = b3._select_input_cube_path(cfg, paths)
    _, cube, wl, _, _ = b3.load_cube_stack(cube_path)
    primary = b3.measure_primary(cube, wl, cfg)
    red = b3.collapse_band(cube, wl, cfg.get("stage01c_red_band_A", [7500.0, 9000.0]), cfg.get("stage01c_bad_windows_A", []))
    fwhm = float(cfg.get("stage01c_psf_fwhm_px") or b3.estimate_fwhm_px(red, primary["pos_yx"]))
    band = [float(v) for v in b3_qc["companion"]["band_used_A"]]
    image = b3.collapse_band(cube, wl, band, bad_windows_A=cfg.get("stage01c_bad_windows_A", []))
    mask = b3._source_mask(image.shape, [primary["pos_yx"]], radius_px=max(2.0, fwhm))
    residual, _ = b3.subtract_azimuthal_median(image, primary["pos_yx"], mask=mask)
    det = b3.detect_restricted_source(
        residual, b3_qc["companion"]["predicted_pos_yx"],
        search_radius_px=float(cfg.get("stage01c_search_radius_px", 10.0)), fwhm_px=fwhm,
        snr_min=float(cfg.get("stage01c_detection_snr_min", 5.0)),
        centroid_stamp_half_size=int(cfg.get("stage01c_centroid_stamp_half_size", 4)), primary_yx=primary["pos_yx"],
        band_used_A=band, peak_merge_radius_px=cfg.get("stage01c_peak_merge_radius_px"))
    qc_yx = [float(v) for v in b3_qc["companion"]["pos_yx"]]
    anchor = float(math.hypot(det.pos_yx[0] - qc_yx[0], det.pos_yx[1] - qc_yx[1]))
    info = {"cube": str(cube_path), "cube_source": input_source, "band_A": band, "fwhm_px_b3": fwhm,
            "primary_yx": [float(v) for v in primary["pos_yx"]],
            "anchor": {"b3_redetected_yx": [float(v) for v in det.pos_yx], "b3_qc_yx": qc_yx,
                       "delta_px": anchor, "tolerance_px": ANCHOR_TOL_PX}}
    return residual, det.pos_yx, info


def compute_stage_c1p(cfg, paths, *, residual=None, start_yx=None, image_info=None):
    """El documento de posiciones de C1p (una copia del QC de B3 con la posición del compañero de la PSF de C1).

    ``residual``/``start_yx``/``image_info`` permiten dar la imagen ya hecha (tests); si faltan, se rehace la de B3
    desde el cubo y se exige el ancla (B3 vuelve a dar la posición de su QC a ≤ 1e-6 px).
    """

    b3_qc = read_json(paths["b3_qc_json"])
    psf_doc = read_json(paths["psf_model_json"])
    if residual is None:
        residual, start_yx, image_info = b3_residual_image(cfg, paths, b3_qc)
        if not image_info["anchor"]["delta_px"] <= ANCHOR_TOL_PX:
            raise PsfPositionError(
                f"B3 rehecho da {image_info['anchor']['b3_redetected_yx']} y su QC dice "
                f"{image_info['anchor']['b3_qc_yx']} (|Δ| = {image_info['anchor']['delta_px']:.2e} px): el QC de B3 no es "
                "de este cubo o de este código; corre B3 otra vez antes de C1p.")
    band = image_info["band_A"]
    background = str(cfg["c1p_background"])
    stamp = int(cfg["c1p_stamp_half_size_px"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        template = psf_template(psf_doc, band)
        fit = fit_psf_position(residual, start_yx, template, stamp_half_size=stamp, background=background)
    if not (fit["success"] and all(np.isfinite([fit["y"], fit["x"], fit["ey"], fit["ex"]]))):
        raise PsfPositionError(f"el ajuste de la PSF no converge o no da errores finitos: {fit}")
    yx_b3 = [float(v) for v in b3_qc["companion"]["pos_yx"]]
    dy, dx = fit["y"] - yx_b3[0], fit["x"] - yx_b3[1]
    d = float(math.hypot(dy, dx))
    if not d <= float(cfg["c1p_max_shift_px"]):
        raise PsfPositionError(
            f"la PSF pone al compañero a {d:.3f} px de B3 (> `c1p_max_shift_px` = {cfg['c1p_max_shift_px']}): el ajuste "
            "se fue a otra parte.")
    err = float(math.sqrt((fit["ey"] ** 2 + fit["ex"] ** 2) / 2))

    doc = copy.deepcopy(b3_qc)
    comp = doc["companion"]
    comp["pos_yx_b3"] = yx_b3
    comp["err_px_b3"] = b3_qc["companion"].get("err_px")
    comp["pos_yx"] = [fit["y"], fit["x"]]
    comp["pos_xy"] = [fit["x"], fit["y"]]
    comp["err_px"] = err
    comp["position_from"] = (f"C1p: PSF de C1 + {background} en el sello de semilado {stamp} px de B3, sobre la imagen "
                             "residual de B3; err_px = rms de ey y ex")
    doc["stage"] = STAGE
    doc["b3_stage"] = b3_qc.get("stage")
    doc["position_refinement"] = {
        "spec": SPEC,
        "inputs": {
            "b3_qc": str(paths["b3_qc_json"]), "b3_qc_sha256": _sha256(paths["b3_qc_json"]),
            "psf_model": str(paths["psf_model_json"]), "psf_model_sha256": _sha256(paths["psf_model_json"]),
            "psf_model_form": psf_doc.get("form"),
        },
        "image": image_info,
        "template": {"half_size_px": template.half_size_px, "step_px": template.step_px,
                     "wavelength_step_A": TEMPLATE_STEP_A, "wavelengths_A": list(template.wavelengths_A),
                     "normalization": "suma 1 en cada λ, media, por px²"},
        "fit": {"profile": "psf_c1", "stamp_half_size_px": stamp, "background": background, **fit},
        "delta_vs_b3": {"dy_px": float(dy), "dx_px": float(dx), "d_px": d, "max_shift_px": float(cfg["c1p_max_shift_px"])},
        "flux_effect_pct": flux_effect(template, (dy, dx)),
        "not_updated": list(NOT_UPDATED),
        "not_updated_reason": ("de B3: la astrometría, los centroides cromáticos, la fuente de campo y la primaria no "
                               "dependen del perfil del compañero o cambian < 1 mas con él (0.02 px × 25 mas)"),
    }
    doc["status"] = "pass"
    return doc


def write_stage_c1p(doc, paths):
    write_json(paths["qc_json"], doc)
    return paths["qc_json"]


def run_stage_c1p(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    cfg = stage_c1p_config_from_run(run_id, project_root=project_root, overrides=overrides,
                                    allow_run_id_mismatch=allow_run_id_mismatch)
    paths = stage_c1p_paths(cfg["run_id"], project_root=cfg["project_root"])
    doc = compute_stage_c1p(cfg, paths)
    write_stage_c1p(doc, paths)
    return {"config": cfg, "paths": paths, "qc": doc}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stage_c1p_psf_position.py",
                                     description="Stage C1p: la posición del compañero con la PSF de C1.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--allow-run-id-mismatch", action="store_true")
    args = parser.parse_args(argv)
    out = run_stage_c1p(args.run_id, project_root=args.project_root, allow_run_id_mismatch=args.allow_run_id_mismatch)
    print(out["paths"]["qc_json"])


__all__ = [
    "PsfPositionError",
    "PsfTemplate",
    "b3_residual_image",
    "compute_stage_c1p",
    "fit_psf_position",
    "flux_effect",
    "main",
    "psf_template",
    "run_stage_c1p",
    "stage_c1p_config_from_run",
    "stage_c1p_paths",
    "write_stage_c1p",
]


if __name__ == "__main__":
    main()
