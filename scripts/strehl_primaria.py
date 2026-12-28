#!/usr/bin/env python3
"""Strehl ratio of the primary star, per exposure and per night, at a known wavelength.

Gives the column "Strehl" of the observing log of the paper (Table 2): the median, per night, of the Strehl
ratio of the primary at 6520 A, next to Halpha, over the exposures of the combined cube. It replaces the header
value `ESO DRS MUSE RTC STREHL`, which the ESO pipeline derives from the AO telemetry and which states no
wavelength (author, 2026-11-23: "si, debe ser reproducible"). The header value does separate the block without
AO correction (the second night of ROXs 12: <0.1 %), but it does not order the other blocks: 34 % and 11 % for the
two nights of ROXs 42B, against 9.7 % and 6.8 % measured here.

Two independent methods:

A. Model (the value of Table 2). Stage C1 fits the AO PSF model of Fetick et al. (2019, `maoppy.Psfao`) to the
   primary in each exposure of the combined cube, in 100 A bins, with the sub-pixel centre free
   (`runs/<RUN>/stages/psf_perobs/params_<exposure>_psfao.csv`). The Strehl ratio of each bin is that of the
   fitted model, `Psfao.strehlOTF` (sum of the OTF over the sum of the diffraction-limited OTF), and it is
   interpolated linearly to the requested wavelength. Bins whose fit did not converge are not used.

B. Brightest pixel (check, from the reduced cubes). The fraction of the flux within `--radio-total` pixels that
   falls in the brightest pixel, divided by the same fraction for a perfect annular pupil (8.0 m, obstruction
   1.116/8.0) integrated over the pixel at the fitted sub-pixel centre. The pixel (25 mas) is larger than the
   diffraction core (17 mas at 6520 A), so one exposure depends on where the star falls in the pixel: from about
   3 % to 20 % in the same night. The median over the exposures of a night agrees with method A.

Values on 2026-11-23 (runs of the paper, 6520 A, median per night, exposures of the combined cube):
  A: ROXs 12, 2022-08-29: 6.3 % (20 exposures); 2022-08-31: 0.19 % (7);
     ROXs 42B, 2022-08-28: 9.7 % (16); 2022-08-30: 6.8 % (4).
  B on the same exposures: 7.0, 0.19, 9.2 and 7.6 %.
Both are measured on the reconstructed cubes, whose resampling smooths the core: the Strehl ratio on the sky is
somewhat higher. Neither depends on the header value.

Reads only; writes only `--tsv`.

uso: python scripts/strehl_primaria.py --project-root RAIZ_CON_RUNS \\
       --run-id ROXs12b_sin270_20261115 --run-id ROXs42Bb_sinbanda_20261111 [--tsv strehl.tsv]
     (check B, from the reduced exposures; one --grupo per night)
     python scripts/strehl_primaria.py --grupo "ROXs12 2022-08-29" \\
       '/mnt/2TB/MUSE_work/ROXs12b_perexp_p2/products/2022-08-29_*/DATACUBE_FINAL.fits'
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
import statistics
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import j1

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAMBDA_A = 6520.0               # next to Halpha
PSFAO_PARAMETROS = ("r0", "C", "A", "alpha", "ratio", "theta", "beta")   # order of maoppy.Psfao
DIAMETRO_M = 8.0                 # effective diameter of the VLT pupil (the secondary mirror is the stop)
OBSTRUCCION = 1.116 / 8.0        # linear central obstruction
VENTANA_A = (6500.0, 6540.0)     # window of channels of method B, around LAMBDA_A
RADIO_TOTAL_PX = 120
FASE_MAX_PX = 0.25
SUBMUESTREO = 41
ARCSEC_RAD = np.pi / (180.0 * 3600.0)


# ----------------------------------------------------------------------------- method A: fitted PSF model

def strehl_de_parametros(params, samp, npix=64):
    """Strehl ratio of a `maoppy.Psfao` model of MUSE NFM (`params` in the order of PSFAO_PARAMETROS), with the
    parameters clipped to the bounds of the model, as `musepipe.psf` does when it builds the PSF."""
    from maoppy.instrument import muse_nfm
    from maoppy.psfmodel import Psfao

    model = Psfao((npix, npix), system=muse_nfm, samp=float(samp))
    low, high = model.bounds
    x = [float(np.clip(v, low[i] + 1e-6 if np.isfinite(low[i]) else -np.inf,
                       high[i] - 1e-6 if np.isfinite(high[i]) else np.inf)) for i, v in enumerate(params)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(model.strehlOTF(x))


def _convergio(fila):
    return str(fila.get("optimizer_success", "True")).strip().lower() in ("true", "1")


def strehl_de_tabla(filas, lam_A=LAMBDA_A):
    """Strehl ratio at `lam_A` from the rows of one `params_*_psfao.csv`: the model of each converged bin,
    interpolated linearly in wavelength. NaN if no two converged bins enclose `lam_A`."""
    buenas = sorted((float(f["lambda_A"]), f) for f in filas if _convergio(f))
    lams = [l for l, _ in buenas]
    if len(lams) < 2 or not (lams[0] <= lam_A <= lams[-1]):
        return float("nan")
    k = int(np.searchsorted(lams, lam_A))
    k = min(max(k, 1), len(lams) - 1)
    (l0, f0), (l1, f1) = buenas[k - 1], buenas[k]
    s0 = strehl_de_parametros([float(f0[p]) for p in PSFAO_PARAMETROS], f0["samp"])
    s1 = strehl_de_parametros([float(f1[p]) for p in PSFAO_PARAMETROS], f1["samp"])
    return float(np.interp(lam_A, [l0, l1], [s0, s1]))


def noche_de_exposicion(exposicion):
    """The night of an exposure id of the pipeline ('2022-08-29_MUSE.2022-08-30T00:00:48.992' -> '2022-08-29')."""
    m = re.match(r"(\d{4}-\d{2}-\d{2})_", exposicion)
    return m.group(1) if m else "?"


def strehl_de_run(run_id, project_root, lam_A=LAMBDA_A):
    """[(night, exposure, Strehl)] for every exposure of a run with an AO model fit (stage C1, per exposure)."""
    from musepipe.paths import RunPaths

    carpeta = RunPaths.from_project_root(run_id, project_root).stage_dir / "psf_perobs"
    archivos = sorted(carpeta.glob("params_*_psfao.csv"))
    if not archivos:
        raise FileNotFoundError(f"no per-exposure AO model fits in {carpeta}")
    out = []
    for a in archivos:
        exposicion = re.match(r"params_(.*)_psfao\.csv$", a.name).group(1)
        with open(a) as fh:
            out.append((noche_de_exposicion(exposicion), exposicion, strehl_de_tabla(list(csv.DictReader(fh)), lam_A)))
    return out


# ----------------------------------------------------------------------------- method B: brightest pixel

def airy_anular(theta_rad, lam_m, diametro_m=DIAMETRO_M, eps=OBSTRUCCION):
    """Point-spread function of a perfect annular pupil, per steradian, for unit total flux."""
    x = np.pi * diametro_m * np.asarray(theta_rad, dtype=float) / lam_m
    x = np.where(x == 0.0, 1e-12, x)
    amp = (2.0 * j1(x) / x - eps**2 * 2.0 * j1(eps * x) / (eps * x)) / (1.0 - eps**2)
    i0 = np.pi * diametro_m**2 * (1.0 - eps**2) / (4.0 * lam_m**2)
    return i0 * amp**2


def fraccion_modelo(lam_A, dx, dy, px_x, px_y, *, caja=1, diametro_m=DIAMETRO_M, eps=OBSTRUCCION,
                    submuestreo=SUBMUESTREO):
    """Fraction of the flux of a perfect point source in a box of `caja` x `caja` pixels centred on the pixel that
    contains the source; the source is at (dx, dy) pixels from the centre of that pixel."""
    lam_m = lam_A * 1e-10
    n = caja * submuestreo
    s = (np.arange(n) + 0.5) / submuestreo - caja / 2.0
    gx, gy = np.meshgrid(s, s)
    theta = np.hypot((gx - dx) * px_x, (gy - dy) * px_y) * ARCSEC_RAD
    dominio = (px_x * px_y / submuestreo**2) * ARCSEC_RAD**2
    return float(np.sum(airy_anular(theta, lam_m, diametro_m, eps)) * dominio)


def _gauss2d(xy, a, x0, y0, s, b):
    x, y = xy
    return (a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2.0 * s**2)) + b).ravel()


def centro_subpixel(img, yp, xp):
    """(dx, dy) of the source from the centre of pixel (yp, xp): 2D Gaussian fit to the 7x7 pixels around it,
    limited to +-0.5 pixels; (0, 0) if the fit fails."""
    cut = np.nan_to_num(np.asarray(img[yp - 3:yp + 4, xp - 3:xp + 4], dtype=float))
    cy, cx = np.indices(cut.shape)
    try:
        popt, _ = curve_fit(_gauss2d, (cx, cy), cut.ravel(), p0=(cut.max(), 3.0, 3.0, 1.0, 0.0), maxfev=4000)
    except (RuntimeError, ValueError):
        return 0.0, 0.0
    return float(np.clip(popt[1] - 3.0, -0.5, 0.5)), float(np.clip(popt[2] - 3.0, -0.5, 0.5))


@dataclass
class Medida:
    strehl: float          # fraction, not per cent
    dx: float
    dy: float
    fraccion_modelo: float
    centrada: bool


def strehl_de_imagen(img, lam_A, px_x, px_y, *, radio_total=RADIO_TOTAL_PX, fase_max=FASE_MAX_PX):
    """Method B on a 2D image with the sky subtracted: Strehl ratio of its brightest source."""
    img = np.asarray(img, dtype=float)
    yp, xp = np.unravel_index(np.argmax(np.nan_to_num(img, nan=-np.inf)), img.shape)
    yy, xx = np.indices(img.shape)
    total = float(np.nansum(img[np.hypot(yy - yp, xx - xp) <= radio_total]))
    dx, dy = centro_subpixel(img, yp, xp)
    pm = fraccion_modelo(lam_A, dx, dy, px_x, px_y)
    return Medida(strehl=(float(img[yp, xp]) / total) / pm, dx=dx, dy=dy, fraccion_modelo=pm,
                  centrada=abs(dx) <= fase_max and abs(dy) <= fase_max)


def mide_exposicion(path, ventana=VENTANA_A, **kw):
    """Method B on one DATACUBE_FINAL. Returns (Medida, header Strehl in per cent)."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as hl:
        h0, h1 = hl[0].header, hl[1].header
        lam0, dlam, crp = h1["CRVAL3"], h1["CD3_3"], h1["CRPIX3"]
        k1 = int(round((ventana[0] - lam0) / dlam + crp - 1))
        k2 = int(round((ventana[1] - lam0) / dlam + crp - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            img = np.nanmean(np.asarray(hl[1].data[k1:k2 + 1], dtype=float), axis=0)
        px_x, px_y = abs(h1["CD1_1"]) * 3600.0, abs(h1["CD2_2"]) * 3600.0
        medida = strehl_de_imagen(img, 0.5 * (ventana[0] + ventana[1]), px_x, px_y, **kw)
        return medida, float(h0.get("HIERARCH ESO DRS MUSE RTC STREHL", np.nan))


# ----------------------------------------------------------------------------- command line

def _resumen(valores):
    v = [x for x in valores if np.isfinite(x)]
    if not v:
        return "n=0"
    return f"n={len(v):2d}  median {statistics.median(v):6.2f}  range {min(v):.2f}-{max(v):.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project-root", default=None, help="root that contains runs/ (from a worktree, the clone that has them)")
    ap.add_argument("--run-id", action="append", default=[], help="method A on this run (repeatable)")
    ap.add_argument("--lambda-A", type=float, default=LAMBDA_A, help="wavelength of method A")
    ap.add_argument("--grupo", nargs=2, action="append", default=[], metavar=("ETIQUETA", "PATRON"),
                    help="method B: label of a night and glob of its DATACUBE_FINAL files (repeatable)")
    ap.add_argument("--ventana", nargs=2, type=float, default=VENTANA_A, metavar=("L1", "L2"))
    ap.add_argument("--radio-total", type=float, default=RADIO_TOTAL_PX)
    ap.add_argument("--tsv", help="write one row per exposure here")
    a = ap.parse_args(argv)
    if not a.run_id and not a.grupo:
        ap.error("give --run-id (method A) and/or --grupo (method B)")

    filas = []
    root = Path(a.project_root) if a.project_root else ROOT
    for run in a.run_id:
        datos = strehl_de_run(run, root, a.lambda_A)
        print(f"A  {run}: Strehl ratio (per cent) of the fitted AO PSF model at {a.lambda_A:.0f} A")
        for noche in sorted({n for n, _, _ in datos}):
            print(f"   {noche}  {_resumen([100 * s for n, _, s in datos if n == noche])}")
        filas += [("A", run, noche, exp, 100 * s, np.nan) for noche, exp, s in datos]
    for etiqueta, patron in a.grupo:
        rutas = sorted(glob.glob(patron))
        if not rutas:
            sys.exit(f"no file matches {patron!r}")
        res = [(p, *mide_exposicion(p, tuple(a.ventana), radio_total=a.radio_total)) for p in rutas]
        print(f"B  {etiqueta}: brightest pixel at {a.ventana[0]:.0f}-{a.ventana[1]:.0f} A  "
              f"{_resumen([100 * m.strehl for _, m, _ in res])}  (header: {_resumen([h for _, _, h in res])})")
        filas += [("B", etiqueta, etiqueta, Path(p).parent.name, 100 * m.strehl, h) for p, m, h in res]
    if a.tsv:
        with open(a.tsv, "w") as fh:
            fh.write("method\tsource\tnight\texposure\tstrehl_pct\tstrehl_header_pct\n")
            for f in filas:
                fh.write("\t".join([f[0], f[1], f[2], f[3], f"{f[4]:.4f}", f"{f[5]:.2f}"]) + "\n")


if __name__ == "__main__":
    main()
