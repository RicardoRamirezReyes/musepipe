"""Cambio 3 de la re-corrida final: la respuesta R(λ) de C2 por exposición (`musepipe/response.py`,
`stage_x01_perexp.measure_response`, `x01_perexp_response`).

Lo que se fija aquí (plan de la re-corrida, § 3, fila 3):

* **Sintético.** Si la fuente es el mismo modelo que da la corrección de apertura y no deja luz en el anillo, R = 1 a
  ≤ 1e-3; con borrón 0, R(B) = R(S) al bit; el borrón no crea ni quita luz (con una caja grande R sigue en 1, con la de
  3 px baja); la fuente lleva la transparencia de su exposición (primaria × 1.2 → R × 1.2) y cae en control + fase del
  compañero. S(λ), el recorte limpio, la norma del combinado y la limpieza de R hacen lo que dicen. La etapa entera,
  sobre un run con un compañero borroso: dividido por R sale su flujo verdadero (sin R, bajo); el producto es el de
  sin R dividido por R, y sin el knob, el del cambio 1 al bit.
* **Real (ensayo de la re-corrida, 17-12).** R por exposición reproduce `RB` de `salida/<obj>_<exp>.npz` a ≤ 1e-6 con
  los mismos núcleos (`K`), y la combinación de esas R con los pesos del ensayo da `R` de `ensayo_<obj>.npz` a ≤ 1e-6.
"""

import glob
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from musepipe import blur as B
from musepipe import response as RS
from musepipe.extraction.product import SpectrumProduct
from musepipe.observations import resolve_observation_plan
from musepipe.psf import evaluate_psf_model
from musepipe.reduction.stream_combine import build_stream_combine_plan
from musepipe.stages import stage_x01_aperture as X1
from musepipe.stages import stage_x01_perexp as PX
from musepipe.stats import robust_sigma_axis0
from tests._datos import raiz_proyecto
from test_observations import _write_run
from test_psf_mixture import component, moffat_doc
from test_stream_combine import make_cube

# ------------------------------------------------------------------ literales (con su origen)
#: Los runs sobre los que corrió el ensayo (`~/muse_noche_20261217_ensayo/respuesta.py`, `RUN`, 17-12).
RUN_DEL_ENSAYO = {"ROXs12b": "ROXs12b_sin270_20261115", "ROXs42Bb": "ROXs42Bb_sinbanda_20261111"}
#: La exposición de ROXs 12 b que la re-corrida deja fuera (`arma.py`, `FUERA`).
FUERA_12B = "2022-08-29_MUSE.2022-08-30T01:26:20.345"
#: El ensayo guardó R por exposición en float32: ≤ 1e-6 cubre su redondeo (~6e-8 en R ≈ 1).
TOL_REAL = 1e-6

ENSAYO = Path(os.environ.get("MUSE_ENSAYO_RECORRIDA", "~/muse_noche_20261217_ensayo")).expanduser()


def _hay_ensayo():
    falta = [r for r in RUN_DEL_ENSAYO.values() if not (raiz_proyecto() / "runs" / r / "stages").is_dir()]
    if falta:
        return False, f"sin los runs del ensayo {falta} en {raiz_proyecto()} (define MUSE_PROJECT_ROOT)"
    if not (ENSAYO / "salida").is_dir():
        return False, f"sin {ENSAYO}/salida (define MUSE_ENSAYO_RECORRIDA)"
    return True, ""


_OK_ENSAYO, _MOTIVO_ENSAYO = _hay_ensayo()
requiere_ensayo = unittest.skipUnless(_OK_ENSAYO, _MOTIVO_ENSAYO)


# ------------------------------------------------------------------ sintéticos: piezas de response.py
def _espectro_psffit(path, wave, flux, apcorr):
    cols = [fits.Column(name="wave_A", format="D", array=np.asarray(wave, float)),
            fits.Column(name="flux", format="D", array=np.asarray(flux, float)),
            fits.Column(name="apcorr", format="D", array=np.asarray(apcorr, float))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="SPECTRUM")]).writeto(path)


class SourceSpectrumTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.wave = 8300.0 + 1.25 * np.arange(400)

    def tearDown(self):
        self._tmp.cleanup()

    def test_flat_flux_gives_flux_over_apcorr_and_nan_are_filled(self):
        flux = np.full(self.wave.size, 100.0)
        flux[[10, 11, 200]] = np.nan
        _espectro_psffit(self.dir / "p.fits", self.wave, flux, np.full(self.wave.size, 2.0))
        S, info = RS.source_spectrum(self.dir / "p.fits", self.wave, max_dwave_A=0.01)
        np.testing.assert_array_equal(S, 50.0)
        self.assertEqual(info["n_channels_interpolated"], 3)
        self.assertEqual(info["column"], "flux/apcorr")

    def test_the_floor_is_five_percent_of_the_red_median(self):
        flux = np.full(self.wave.size, 100.0)
        flux[:150] = -30.0                     # un tramo negativo largo: la mediana corrida no lo borra
        _espectro_psffit(self.dir / "p.fits", self.wave, flux, np.ones(self.wave.size))
        S, info = RS.source_spectrum(self.dir / "p.fits", self.wave, max_dwave_A=0.01)
        self.assertAlmostEqual(info["median_floor_band"], 100.0)
        self.assertEqual(float(S.min()), 5.0)
        self.assertTrue(np.all(S >= 5.0))

    def test_a_spectrum_shorter_than_the_running_median_is_refused(self):
        # Sin esto, `median_filter` de SciPy escribe fuera de su memoria y el proceso aborta.
        w = self.wave[:40]
        _espectro_psffit(self.dir / "p.fits", w, np.ones(w.size), np.ones(w.size))
        with self.assertRaisesRegex(RS.ResponseError, "mediana corrida"):
            RS.source_spectrum(self.dir / "p.fits", w, max_dwave_A=0.01)

    def test_another_grid_is_refused(self):
        _espectro_psffit(self.dir / "p.fits", self.wave + 0.5, np.ones(self.wave.size), np.ones(self.wave.size))
        with self.assertRaises(RS.ResponseError):
            RS.source_spectrum(self.dir / "p.fits", self.wave, max_dwave_A=0.01)


def _gauss(n, c, sigma, amp=1.0):
    yy, xx = np.indices((n, n), dtype=float)
    return amp * np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * sigma ** 2))


class CleaningTests(unittest.TestCase):
    """El recorte de la primaria: no finitos, fuente de campo, binaria."""

    def setUp(self):
        self.n = 2 * RS.STAMP_HALF_PX + 1
        self.prim = _gauss(101, (50.0, 50.0), 1.6, 1000.0)
        self.wave = np.array([8500.0, 8501.25, 8502.5])

    def _cubo(self, img):
        return np.repeat(img[None], self.wave.size, axis=0)

    def test_the_field_source_is_covered_with_the_mirror_image(self):
        # Una primaria simétrica en el centro de un píxel: el disco tapado recibe lo que hay al otro lado, que es la
        # primaria sola. La fuente de campo (16 px, como en ROXs 42B) desaparece.
        off = (-8.8, 13.5)
        campo = _gauss(101, (50.0 + off[0], 50.0 + off[1]), 1.0, 100.0)
        st = RS.clean_primary_stamps(self._cubo(self.prim + campo), self.wave, (50, 50), (40.0, 40.0),
                                     RS.StampCleaning(field_offset_yx=off))
        ref = self.prim[10:91, 10:91]
        self.assertEqual(st.shape, (3, self.n, self.n))
        self.assertLessEqual(float(np.max(np.abs(st - ref[None]))), 1e-6 * 1000.0)

    def test_non_finite_pixels_become_zero(self):
        img = self.prim.copy()
        img[45, 47] = np.nan
        st = RS.clean_primary_stamps(self._cubo(img), self.wave, (50, 50), (40.0, 40.0))
        self.assertEqual(float(st[0, 35, 37]), 0.0)
        self.assertTrue(np.all(np.isfinite(st)))

    def test_the_binary_uses_the_ratio_of_each_channel(self):
        coef = (1e-3, -8.4)                     # f(λ) = 0.1, 0.10125, 0.1025
        off = (-1.7095, -1.0682)
        st = RS.clean_primary_stamps(self._cubo(self.prim), self.wave, (50, 50), (40.0, 40.0),
                                     RS.StampCleaning(binary_ratio_coef=coef, binary_offset_yx=off))
        f = np.clip(np.polyval(coef, self.wave), 0.0, None)
        esperado = B.separate_primary(self._cubo(self.prim)[:, 10:91, 10:91].astype(float), f, np.asarray(off))
        np.testing.assert_allclose(st, esperado, rtol=0, atol=1e-9)

    def test_a_stamp_off_the_cube_is_an_error(self):
        with self.assertRaises(RS.ResponseError):
            RS.clean_primary_stamps(self._cubo(self.prim), self.wave, (30, 50), (40.0, 40.0))


class ReferenceTests(unittest.TestCase):
    def test_centroid_and_norm_of_a_centred_primary(self):
        wave = np.array([8500.0, 8501.25, 8502.5])
        img = _gauss(81, (40.0, 40.0), 1.6, 1.0)
        st = np.stack([img * 1000.0, img * 0.0, img * 1200.0])
        ref = RS.primary_reference(st, wave, (85.0, 85.0), (85, 85), 10.0)
        np.testing.assert_allclose(ref.frac0_yx, 0.0, atol=1e-9)
        yy, xx = np.indices((81, 81), dtype=float)
        dentro = np.hypot(yy - 40.0, xx - 40.0) <= 10.0
        np.testing.assert_allclose(ref.norm, [1000.0 * img[dentro].sum(), 0.0, 1200.0 * img[dentro].sum()],
                                   rtol=1e-12)
        self.assertEqual(ref.valid.tolist(), [True, False, True])


class SourceImageTests(unittest.TestCase):
    def setUp(self):
        self.n = 81
        self.st = np.stack([_gauss(self.n, (40.0, 40.0), 1.6, a) for a in (1000.0, 800.0)])
        self.ref = RS.PrimaryReference(frac0_yx=np.zeros(2), norm=np.array([1000.0, 800.0]) * 2 * np.pi * 1.6 ** 2,
                                       valid=np.array([True, True]), norm_radius_px=10.0)
        self.fr, self.di = RS.source_offset((0.37, -0.21), self.ref.frac0_yx)

    def test_the_offset_splits_into_fraction_and_integer(self):
        np.testing.assert_allclose(self.fr, [0.37, 0.79])
        self.assertEqual(self.di.tolist(), [0, -1])

    def test_zero_blur_is_no_blur_bit_for_bit(self):
        a = RS.source_images(self.st, None, 0.3, self.fr, self.ref)
        b = RS.source_images(self.st, (0.0, 0.0), 0.3, self.fr, self.ref)
        np.testing.assert_array_equal(a, b)

    def test_the_blur_keeps_the_light(self):
        a = RS.source_images(self.st, None, 0.3, self.fr, self.ref)
        b = RS.source_images(self.st, (0.8, 0.5), 0.3, self.fr, self.ref)
        np.testing.assert_allclose(b.sum(axis=(1, 2)), a.sum(axis=(1, 2)), rtol=1e-9)
        np.testing.assert_allclose(a.sum(axis=(1, 2)), 1.0, rtol=1e-6)     # brillo 1: norma de la gaussiana

    def test_the_source_centre_is_h_plus_phase_minus_the_integer_part(self):
        a = RS.source_images(self.st, (0.6, 0.4), 0.3, self.fr, self.ref)[0]
        yy, xx = np.indices(a.shape, dtype=float)
        c = np.array([(a * yy).sum(), (a * xx).sum()]) / a.sum()
        np.testing.assert_allclose(c, 40.0 + np.array([0.37, -0.21]) - self.di, atol=1e-3)

    def test_an_invalid_channel_gives_no_source(self):
        ref = RS.PrimaryReference(frac0_yx=np.zeros(2), norm=self.ref.norm, valid=np.array([True, False]),
                                  norm_radius_px=10.0)
        self.assertEqual(float(np.abs(RS.source_images(self.st, None, 0.0, self.fr, ref)[1]).max()), 0.0)


class CombinationTests(unittest.TestCase):
    def test_the_median_is_over_the_controls_and_ignores_nan(self):
        x = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, np.nan], [2.0, 4.0, np.nan]])
        r = RS.median_over_controls(x)
        self.assertEqual(r[:2].tolist(), [2.0, 3.0])
        self.assertTrue(np.isnan(r[2]))

    def test_bad_channels_are_interpolated_and_good_ones_kept(self):
        raw = np.array([1.0, np.nan, 1.2, 7.0, 0.1, 1.1, 1.05])
        R, rellenos = RS.sanitize_response(raw)
        self.assertEqual(rellenos.tolist(), [False, True, False, True, True, False, False])
        np.testing.assert_array_equal(R[~rellenos], raw[~rellenos])
        np.testing.assert_allclose(R[[1, 3, 4]], [1.1, 1.2 - 0.1 / 3, 1.2 - 0.2 / 3])

    def test_without_two_valid_channels_there_is_no_response(self):
        with self.assertRaises(RS.ResponseError):
            RS.sanitize_response(np.array([np.nan, 0.1, 1.0, 9.0]))


# ------------------------------------------------------------------ sintéticos: la medida de una exposición
MODELO = moffat_doc(3.5, norm_radius=10.0, beta=6.0)   # alas empinadas: sin luz que valga en el anillo de 8–14 px
WAVE = np.array([8500.0, 8501.25, 8502.5, 8503.75])
CAJA3 = {"kind": "box", "size": 3}


def _primaria(shape, centro, flujos, modelo=MODELO, fondo=0.0):
    """La primaria = el modelo, con fondo 0: la norma del combinado suma todo lo que hay dentro de su radio, sin restar
    pedestal (como el prototipo: los cubos vienen con el cielo restado), así que un fondo plano la subiría."""

    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    return np.stack([fondo + f * evaluate_psf_model(modelo, float(w), yy - centro[0], xx - centro[1])
                     for w, f in zip(WAVE, flujos)])


class MeasureResponseTests(unittest.TestCase):
    """R en una exposición sintética donde la primaria ES el modelo que da la corrección de apertura."""

    def setUp(self):
        self.shape = (121, 121)
        self.star = (60.0, 60.0)               # en el centro de un píxel: el centroide de disco no tiene sesgo
        self.comp = (60.37, 82.21)             # fase (0.37, 0.21)
        self.flujos = np.array([1000.0, 1200.0, 900.0, 1100.0])
        self.cubo = _primaria(self.shape, self.star, self.flujos)
        self.controles = {"box3": [(82, 60), (38, 60), (60, 38), (76, 76)], "box17": [(82, 60), (38, 60)]}
        self.S = np.array([40.0, 50.0, 45.0, 60.0])      # el brillo del compañero
        stamps = RS.clean_primary_stamps(self.cubo, WAVE, (60, 60), (40.0, 40.0))
        self.ref = RS.primary_reference(stamps, WAVE, self.star, (60, 60), 10.0)
        self._fase(self.comp)

    def _fase(self, comp):
        self.comp = comp
        self.fr, self.di = RS.source_offset(np.asarray(comp) - np.round(comp), self.ref.frac0_yx)

    def _R(self, kernel=None, cubo=None, apertura=CAJA3, anillo=(8.0, 14.0, 5.0)):
        cubo = self.cubo if cubo is None else cubo
        etiqueta = PX.aperture_label(apertura)
        ctrl = {etiqueta: self.controles[etiqueta]}
        base = PX.measure_exposure(cubo, WAVE, MODELO, companion_yx=self.comp, star_yx=self.star, controls_yx=ctrl,
                                   apertures=[apertura], annulus_bkg_px=list(anillo))
        stamps = RS.clean_primary_stamps(cubo, WAVE, (60, 60), (40.0, 40.0))
        angle = B.direction_angle(np.asarray(self.comp) - np.asarray(self.star))
        fuente = RS.source_images(stamps, kernel, angle, self.fr, self.ref)
        return PX.measure_response(cubo, WAVE, MODELO, base, source=fuente, source_di_yx=self.di, amplitude=self.S,
                                   valid=self.ref.valid, companion_yx=self.comp, star_yx=self.star, controls_yx=ctrl,
                                   apertures=[apertura], annulus_bkg_px=list(anillo))[etiqueta]["by_control"]

    def test_the_model_as_source_gives_one(self):
        # Con el compañero en fase 0 la fuente no se interpola: lo que se mide es la norma y la colocación.
        self._fase((60.0, 82.0))
        R = self._R()
        self.assertEqual(R.shape, (4, 4))
        self.assertLessEqual(float(np.max(np.abs(R - 1.0))), 1e-3)

    def test_the_subpixel_shift_lowers_r_by_at_most_three_per_mil(self):
        # El desplazamiento fraccionario es un spline de orden 3 (el del prototipo), que suaviza el pico: con FWHM
        # 3.5 px, R − 1 = −1.1e-3 en fase (0.37, 0.21) y −1.8e-3 en (0.5, 0.5); con 2.5 px, −1.5e-3 y −2.7e-3
        # (medido el 19-12). Los runs tienen fases (0.28, 0.53) en 42B b y (0.59, 0.03) en 12 b.
        for comp in ((60.37, 82.21), (60.5, 82.5)):
            self._fase(comp)
            R = self._R()
            with self.subTest(fase=comp):
                self.assertLessEqual(float(np.max(R)), 1.0)
                self.assertGreaterEqual(float(np.min(R)), 1.0 - 3e-3)

    def test_zero_blur_is_no_blur(self):
        np.testing.assert_array_equal(self._R(kernel=(0.0, 0.0)), self._R(kernel=None))

    def test_the_source_carries_the_transparency_of_its_exposure(self):
        # La norma es la del combinado: una exposición con la primaria 1.2 veces más brillante pone una fuente 1.2
        # veces más brillante, como pondría al compañero.
        cubo = _primaria(self.shape, self.star, 1.2 * self.flujos)
        np.testing.assert_allclose(self._R(cubo=cubo), 1.2 * self._R(), rtol=1e-6)

    def test_the_blur_lowers_the_box_but_not_a_big_aperture(self):
        grande = {"kind": "box", "size": 17}
        r3 = self._R(kernel=(0.8, 0.5))
        r17 = self._R(kernel=(0.8, 0.5), apertura=grande, anillo=(20.0, 26.0, 12.0))
        self.assertLess(float(np.max(r3)), 0.97)
        self.assertLessEqual(float(np.max(np.abs(r17 - 1.0))), 2e-3)

    def test_an_invalid_channel_is_nan(self):
        ref = self.ref
        self.ref = RS.PrimaryReference(frac0_yx=ref.frac0_yx, norm=ref.norm, valid=np.array([True, False, True, True]),
                                       norm_radius_px=10.0)
        R = self._R()
        self.assertTrue(np.all(np.isnan(R[:, 1])))
        self.assertTrue(np.all(np.isfinite(R[:, [0, 2, 3]])))


# ------------------------------------------------------------------ sintético: la etapa entera
CROP = 100
PAD = 4
CHAIN = 90
NZ = 90                        # ≥ los 81 canales de la mediana corrida del brillo
CRVAL3 = 8500.0
DCOMP = (0.37, 38.21)          # compañero − primaria (px): fuera de los 30 + 8 px de la fuente, como en los runs
KERNEL = (0.6, 0.4)            # el borrón del compañero (FWHM 1.2 px: fiable)
F_PRIM = 1000.0
F_COMP = 120.0


def _compañero(shape, centro, wave, angle):
    """F_COMP × (K ⊗ modelo) con centro en `centro`: el modelo muestreado en su fase y ensanchado en Fourier."""

    yy, xx = np.indices(tuple(shape), dtype=float)
    m = np.stack([evaluate_psf_model(MODELO, float(w), yy - centro[0], xx - centro[1]) for w in wave])
    return F_COMP * B.convolve_blur(m, KERNEL[0], KERNEL[1], angle, npad=RS.BLUR_NPAD)


def _run_con_compañero(root, run_id="obj", extra=None, dcomp=DCOMP):
    """Tres exposiciones (una por noche) con la primaria = el modelo, en el centro de un píxel, y un compañero
    borroso; su plan, la mezcla, B1, B3, el cubo combinado y el espectro del brillo."""

    estrellas = [(56.0, 56.0), (55.0, 57.0), (57.0, 55.0)]
    shape = (112, 112)
    wave = CRVAL3 + 1.25 * np.arange(NZ)
    angle = B.direction_angle(dcomp)
    cubos = []
    for i, s in enumerate(estrellas):
        eid = f"2022-08-2{i}_MUSE.exp{i:02d}"
        path = root / "cubes" / eid / "DATACUBE_FINAL.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        make_cube(path, y_center=s[0], x_center=s[1], nz=NZ, shape=shape, crval3=CRVAL3, mjd_obs=59819.0 + i)
        escena = (_primaria(shape, s, np.full(NZ, F_PRIM))[:1].repeat(NZ, axis=0)
                  + _compañero(shape, (s[0] + dcomp[0], s[1] + dcomp[1]), wave, angle))
        with fits.open(path, mode="update") as h:
            h["DATA"].data = escena.astype(np.float32)
        cubos.append(path)
    cfg = {"perexp_dir": str(root / "cubes"), "x01_apertures": [CAJA3], "x01_control_apertures": 8,
           "x01_annulus_bkg_px": [8.0, 14.0, 5.0], "x01_wframe": "barycentric", "x01_extraction": "per_exposure",
           "x01_perexp_response_source_spectrum": str(root / "psffit.fits")}
    cfg.update(extra or {})
    run = _write_run(root, run_id, cfg)
    plan = build_stream_combine_plan([str(p) for p in cubos], run_id=run_id, output=str(root / "combined.fits"),
                                     crop_npix=CROP, pad=PAD, chunk_channels=8)
    (run / "stages" / "stream_combine_plan.json").write_text(json.dumps(plan.as_dict()), encoding="utf-8")
    obs = resolve_observation_plan(run_id, project_root=root)
    (run / "stages" / "observation_plan.json").write_text(json.dumps(obs.to_json()), encoding="utf-8")
    mezcla = {"form": "mixture", "norm_radius_px": 10.0,
              "components": [component(e.exposure_id, MODELO) for e in obs.exposures]}
    (run / "stages" / "psf_model_mixture.json").write_text(json.dumps(mezcla), encoding="utf-8")
    (run / "stages" / "psf_model.json").write_text(json.dumps(MODELO), encoding="utf-8")
    off = CROP // 2 - CHAIN // 2
    # La primaria cae en el píxel CROP // 2 de la ventana (centro medido = verdadero, en el centro de un píxel).
    prim = (CROP // 2 - off, CROP // 2 - off)
    (run / "stages" / "stage01c_qc.json").write_text(json.dumps({
        "primary": {"pos_yx": [float(prim[0]), float(prim[1])]},
        "companion": {"pos_yx": [prim[0] + dcomp[0], prim[1] + dcomp[1]]}}), encoding="utf-8")
    (run / "stages" / "stage01_qc.json").write_text(json.dumps({
        "crop_bounds_per_cube": [{"cube_index": 0, "y1": off, "y2": off + CHAIN, "x1": off, "x2": off + CHAIN}],
        "spatial_shifts": [{"cube_index": 0, "shift_y": 0.0, "shift_x": 0.0}]}), encoding="utf-8")
    fits.HDUList([fits.PrimaryHDU(np.zeros((NZ, CHAIN, CHAIN), dtype=np.float32)),
                  fits.ImageHDU(wave, name="WAVELENGTH")]).writeto(run / "stages" / "cube_residual_local_object.fits")
    from musepipe.stages.stage_e01_perobs import load_aligned_exposure

    comb = np.mean([load_aligned_exposure(e, obs.plan)[0] for e in obs.exposures], axis=0)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(comb[None, :, off:off + CHAIN, off:off + CHAIN], name="CUBES"),
                  fits.ImageHDU(wave, name="WAVELENGTH")]).writeto(run / "stages" / "stage02_xcorr_cube_stack.fits")
    _espectro_psffit(root / "psffit.fits", wave, np.full(NZ, 2.0 * F_COMP), np.full(NZ, 2.0))
    return run, obs


class EndToEndTests(unittest.TestCase):
    """C2 por exposición con la respuesta, sobre un run sintético con un compañero borroso."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.run_dir, cls.obs = _run_con_compañero(cls.root)
        st = cls.run_dir / "stages"

        def corre(**extra):
            out = X1.run_stage_x01("obj", project_root=cls.root, overrides=extra or None)
            z = dict(np.load(st / "spec_aperture_controls.npz"))
            r = dict(np.load(st / PX.RESPONSE_PRODUCT)) if (st / PX.RESPONSE_PRODUCT).exists() else None
            return out, SpectrumProduct.read(st / "spec_aperture_object.fits"), z, r

        cls.sin = corre()
        cls.falso = corre(x01_perexp_response=False)
        cls.con = corre(x01_perexp_response=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_dividing_by_r_gives_the_true_flux_of_the_blurred_companion(self):
        # El compañero es F_COMP × (K ⊗ modelo) y el modelo vale 1 dentro de su radio de normalización: dividido por R,
        # su flujo es F_COMP. Sin R, la caja de 3 px pierde lo que el borrón saca de ella.
        con, sin = self.con[1].flux, self.sin[1].flux
        self.assertLessEqual(float(np.max(np.abs(con / F_COMP - 1.0))), 3e-3)
        self.assertLess(float(np.max(sin / F_COMP)), 0.97)

    def test_the_kernels_are_the_blur_put_in(self):
        k = self.con[0]["qc"]["extraction"]["response_division"]["blur"]["kernels"]["exposures"]
        self.assertEqual(len(k), 3)
        for fila in k:
            self.assertTrue(fila["reliable"])
            self.assertAlmostEqual(fila["sigma_r_px"], KERNEL[0], delta=0.05)
            self.assertAlmostEqual(fila["sigma_t_px"], KERNEL[1], delta=0.05)

    def test_the_product_is_the_one_without_r_divided_by_r(self):
        R = self.con[3]["box3_response"]
        np.testing.assert_allclose(self.con[1].flux * R, self.sin[1].flux, rtol=1e-13)
        np.testing.assert_allclose(self.con[2]["control_spectra"] * R, self.sin[2]["control_spectra"], rtol=1e-13)
        np.testing.assert_array_equal(self.con[2]["control_spectra_raw"], self.sin[2]["control_spectra_raw"])
        np.testing.assert_array_equal(self.con[1].flux_err_emp, robust_sigma_axis0(self.con[2]["control_spectra"]))
        self.assertEqual(self.con[1].header["RESPDIV"], "blurred_primary")
        self.assertNotIn("RESPDIV", self.sin[1].header)

    def test_the_qc_and_the_product_say_what_was_done(self):
        out, _p, _z, r = self.con
        rd = out["qc"]["extraction"]["response_division"]
        self.assertTrue(rd["division"])
        self.assertEqual(rd["product"], PX.RESPONSE_PRODUCT)
        self.assertEqual(out["qc"]["products"]["response"], str(self.run_dir / "stages" / PX.RESPONSE_PRODUCT))
        self.assertEqual(len(rd["source_spectrum"]["sha256"]), 64)
        self.assertEqual(len(rd["primary_reference"]["cube_sha256"]), 64)
        self.assertIn("box3", rd["by_aperture"])
        n_ctrl = len(out["qc"]["extraction"]["controls_chain_yx"]["box3"])
        self.assertEqual(r["box3_by_control"].shape, (n_ctrl, NZ))
        self.assertEqual(r["box3_by_exposure_median"].shape, (3, NZ))
        self.assertEqual(r["exposures"].tolist(), [e.exposure_id for e in self.obs.exposures])
        np.testing.assert_allclose(r["source_spectrum"], F_COMP)

    def test_without_the_knob_it_is_change_1_bit_for_bit(self):
        for a, b in ((self.sin[1].flux, self.falso[1].flux), (self.sin[1].flux_err, self.falso[1].flux_err),
                     (self.sin[2]["control_spectra"], self.falso[2]["control_spectra"])):
            np.testing.assert_array_equal(a, b)
        self.assertIsNone(self.sin[3])
        self.assertEqual(self.sin[0]["qc"]["extraction"]["response_division"],
                         "no (`x01_perexp_response` no está puesto)")


class KnobTests(unittest.TestCase):
    def test_the_knob_is_a_boolean(self):
        self.assertFalse(PX.response_enabled({}))
        self.assertTrue(PX.response_enabled({"x01_perexp_response": True}))
        with self.assertRaises(PX.PerExposureExtractionError):
            PX.response_enabled({"x01_perexp_response": "yes"})

    def test_in_the_combined_cube_mode_it_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_run(root, "obj", {"x01_perexp_response": True})
            (root / "runs" / "obj" / "stages" / "cube_residual_local_object.fits").touch()
            with self.assertRaisesRegex(PX.PerExposureExtractionError, "per_exposure"):
                X1.run_stage_x01("obj", project_root=root)

    def test_a_companion_inside_the_source_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _run_con_compañero(root, extra={"x01_perexp_response": True}, dcomp=(0.37, 30.21))
            with self.assertRaisesRegex(PX.PerExposureExtractionError, "copia de él mismo"):
                X1.run_stage_x01("obj", project_root=root)

    def test_without_the_source_spectrum_it_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _run_con_compañero(root, extra={"x01_perexp_response": True, "x01_perexp_response_source_spectrum": None})
            with self.assertRaisesRegex(PX.PerExposureExtractionError, "x01_perexp_response_source_spectrum"):
                X1.run_stage_x01("obj", project_root=root)


# ------------------------------------------------------------------ datos reales: el ensayo
def _clave(exposure_id):
    return exposure_id.replace(":", "")


def _prepara(obj):
    from musepipe.io import read_json

    run = RUN_DEL_ENSAYO[obj]
    cfg = X1.stage_x01_config_from_run(run, project_root=raiz_proyecto())
    # El brillo del compañero que usó el ensayo: el PSF fitting del propio run (`etapa1.py`, `prepara`).
    cfg["x01_perexp_response_source_spectrum"] = str(raiz_proyecto() / "runs" / run / "stages" / "spec_psffit_object.fits")
    paths = X1.stage_x01_paths(run, raiz_proyecto())
    cubo, wave_chain, *_ = X1._load_residual_cube(paths, cfg)
    forma = cubo.shape[1:]
    del cubo
    obs = resolve_observation_plan(run, project_root=raiz_proyecto(),
                                   plan_json=paths["paths"].stage_dir / "observation_plan.json")
    geo, pos = PX._geometry(paths, cfg, obs.plan, forma)
    # Los núcleos del ensayo salieron de todas las exposiciones del plan (`nucleos`, borron_<obj>.json).
    prep = PX.prepare_response(cfg, paths, obs.plan, geo, obs.exposures, read_json(pos), wave_chain, max_workers=4)
    return cfg, paths, obs, geo, prep


def _respuesta(obj, cfg, paths, obs, geo, prep, exposiciones):
    from musepipe.growth_curve import resolve_flux_convention
    from musepipe.io import read_json
    from musepipe.stages.stage_e01_perobs import load_aligned_exposure
    from musepipe.stages.stage_e01b_perobs_subtract import models_by_exposure

    st = paths["paths"].stage_dir
    modelos = models_by_exposure(read_json(st / "psf_model_mixture.json"))
    gc, _c = resolve_flux_convention(cfg, st, knob="x01_flux_convention")
    anillo = cfg.get("x01_annulus_bkg_px", [8.0, 14.0, 30.0])

    def una(e):
        cubo, _s, wave = load_aligned_exposure(e, obs.plan)
        del _s
        base = PX.measure_exposure(cubo, wave, modelos[e.exposure_id], companion_yx=geo.companion_window_yx,
                                   star_yx=geo.primary_window_yx, controls_yx=geo.controls_window_yx,
                                   apertures=cfg["x01_apertures"], annulus_bkg_px=anillo, growth_curve=gc)
        r = PX.response_for_exposure(prep, cubo, wave, modelos[e.exposure_id], base, e.exposure_id, geo,
                                     apertures=cfg["x01_apertures"], annulus_bkg_px=anillo,
                                     aperture_correction=cfg.get("x01_aperture_correction", "auto"))
        return e.exposure_id, r["box3"]["by_control"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(una, exposiciones))


def _primera_de_cada_noche(exps):
    vistas, out = set(), []
    for e in exps:
        noche = e.exposure_id.split("_")[0]
        if noche not in vistas:
            vistas.add(noche)
            out.append(e)
    return out


@pytest.mark.external_data
@pytest.mark.slow
@requiere_ensayo
class RehearsalResponseTests(unittest.TestCase):
    """R por exposición contra la del ensayo (`respuesta.py`, `RB`, variante B), exposición a exposición."""

    medidas = {}

    @classmethod
    def setUpClass(cls):
        for obj, cuales in (("ROXs42Bb", lambda x: x[:1]), ("ROXs12b", _primera_de_cada_noche)):
            cfg, paths, obs, geo, prep = _prepara(obj)
            cls.medidas[obj] = (prep, _respuesta(obj, cfg, paths, obs, geo, prep, cuales(obs.exposures)))

    def test_the_kernels_are_the_rehearsal_ones(self):
        for obj, (prep, r) in self.medidas.items():
            for eid in r:
                z = np.load(ENSAYO / "salida" / f"{obj}_{_clave(eid)}.npz")
                with self.subTest(obj=obj, exposicion=eid):
                    np.testing.assert_array_equal(np.asarray(prep.kernels.kernel(eid)), z["K"])

    def test_the_response_by_exposure_is_rb(self):
        for obj, (_prep, r) in self.medidas.items():
            self.assertEqual(len(r), 1 if obj == "ROXs42Bb" else 2)     # 12 b: las noches del 29-08 y del 31-08
            for eid, R in r.items():
                RB = np.load(ENSAYO / "salida" / f"{obj}_{_clave(eid)}.npz")["RB"].astype(np.float64)
                with self.subTest(obj=obj, exposicion=eid):
                    self.assertEqual(R.shape, (33, RB.shape[1]))
                    np.testing.assert_array_equal(np.isnan(R), np.isnan(RB))
                    self.assertLessEqual(float(np.nanmax(np.abs(R - RB))), TOL_REAL)


@pytest.mark.external_data
@pytest.mark.slow
@requiere_ensayo
class RehearsalCombinationTests(unittest.TestCase):
    """La combinación de las R por exposición del ensayo, con sus pesos, contra `ensayo_<obj>.npz`."""

    def test_the_combined_response_is_r_of_the_rehearsal(self):
        for obj in RUN_DEL_ENSAYO:
            e = np.load(ENSAYO / f"ensayo_{obj}.npz", allow_pickle=True)
            fs = sorted(glob.glob(str(ENSAYO / "salida" / f"{obj}_*.npz")))    # el orden de `arma.py`
            usadas = e["pesos"] > 0
            self.assertEqual(int((~usadas).sum()), 1 if obj == "ROXs12b" else 0)
            RB = [np.load(f)["RB"].astype(np.float64) for f, u in zip(fs, usadas) if u]
            por_control = PX.combine_weighted(RB, PX.normalise(e["pesos"][usadas]))
            R, rellenos = RS.sanitize_response(RS.median_over_controls(por_control))
            with self.subTest(obj=obj):
                self.assertLessEqual(float(np.max(np.abs(R - e["R"]))), TOL_REAL)
                np.testing.assert_allclose(e["sin_dividir"][0] / R, e["obj"], rtol=TOL_REAL)
                np.testing.assert_allclose(e["sin_dividir"][1:] / R, e["ctrl"], rtol=TOL_REAL)
                self.assertGreater(int(rellenos.sum()), 0)       # el filtro del láser no tiene norma


if __name__ == "__main__":
    unittest.main()
