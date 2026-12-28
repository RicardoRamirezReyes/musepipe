"""Cambio 1 de la re-corrida final: C2 por exposición (`x01_extraction = "per_exposure"`, `stage_x01_perexp`).

Lo que se fija aquí (plan de la re-corrida, § 3, fila 1):

* **Sintético.** Una fuente conocida en una exposición se recupera EXACTA (caja × corrección de apertura de su modelo,
  menos un fondo plano que el anillo quita entero); los pesos suman 1; una exposición excluida no entra (cambiarle
  los datos no cambia nada); la ley `filter_band` es 1/σ² de verdad (controles × s → peso / s²); el marco de la
  cadena y la ventana del plan se encajan con el recorte que B1 declara o la etapa para; el modo de siempre no se
  entera del knob.
* **Real (ensayo de la re-corrida, 17-12).** La medida por exposición reproduce la del ensayo (`respuesta.py`), la
  combinación reproduce `sin_dividir` de `ensayo_<obj>.npz` a ≤ 1e-6, y los pesos del filtro dan las cifras de los
  prototipos: 1814.9 con las 27 de ROXs 12 b y pesos en Hα (V0b del ensayo) y 1745.4 con las 26 y la banda vecina
  (`~/muse_sesion_20261218/pesos_partidos`, decisión 9).
"""

import glob
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from musepipe.apertures import aperture_weights
from musepipe.extraction.aperture import control_aperture_spectra
from musepipe.extraction.product import SpectrumProduct
from musepipe.observations import resolve_observation_plan
from musepipe.psf import evaluate_psf_model
from musepipe.reduction.stream_combine import build_stream_combine_plan
from musepipe.stages import stage_x01_aperture as X1
from musepipe.stages import stage_x01_perexp as PX
from tests._datos import raiz_proyecto
from test_observations import _exposures, _write_run
from test_psf_mixture import component, moffat_doc

# ------------------------------------------------------------------ literales (con su origen)
#: Los runs sobre los que corrió el ensayo (`~/muse_noche_20261217_ensayo/respuesta.py`, `RUN`, 17-12). No salen de
#: `targets/`, que todavía nombra los runs anteriores (cambio 11 del plan).
RUN_DEL_ENSAYO = {"ROXs12b": "ROXs12b_sin270_20261115", "ROXs42Bb": "ROXs42Bb_sinbanda_20261111"}
#: La exposición de ROXs 12 b que la re-corrida deja fuera (plan de pruebas del 16-12; `arma.py`, `FUERA`).
FUERA_12B = "2022-08-29_MUSE.2022-08-30T01:26:20.345"
#: FWHM de la LSF con que corrieron los prototipos (`arma.py` y `pesos_partidos/mide.py`, `LSF`).
LSF_PROTOTIPOS_A = 2.2796
#: Cifras de los prototipos, impresas con un decimal: se comparan a medio decimal.
V0B_HALPHA_27 = 1814.9          # ensayo, RESULTADO_espectros.txt: «filtro de E1 con todas: 1814.9 (pesos en Hα)»
VECINA_26_H = 1745.4            # pesos_partidos, RESULTADO.txt: «pesos de la banda vecina H 1745.4  SD 140.9»
VECINA_26_SD = 140.9
VECINA_26_NOCHE_MALA_PCT = 0.83  # misma línea: «noche del 31-08 0.83 %»

ENSAYO = Path(os.environ.get("MUSE_ENSAYO_RECORRIDA", "~/muse_noche_20261217_ensayo")).expanduser()
P5_FONDO = Path(os.environ.get("MUSE_P5_FONDO", "~/muse_sesion_20261216/p5_fondo")).expanduser()


def _hay_ensayo():
    falta = [r for r in RUN_DEL_ENSAYO.values() if not (raiz_proyecto() / "runs" / r / "stages").is_dir()]
    if falta:
        return False, f"sin los runs del ensayo {falta} en {raiz_proyecto()} (define MUSE_PROJECT_ROOT)"
    if not (ENSAYO / "salida").is_dir():
        return False, f"sin {ENSAYO}/salida (define MUSE_ENSAYO_RECORRIDA)"
    return True, ""


_OK_ENSAYO, _MOTIVO_ENSAYO = _hay_ensayo()
requiere_ensayo = unittest.skipUnless(_OK_ENSAYO, _MOTIVO_ENSAYO)


# ------------------------------------------------------------------ sintéticos
def _fuente(model, wave, shape, yx, flux, r_corte):
    """La imagen del modelo de PSF centrada en `yx`, con flujo `flux` en la caja 3 tras la corrección, y cero desde
    `r_corte`: así el anillo no ve al compañero y el flujo recuperado tiene que ser exacto."""

    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    dy, dx = yy - yx[0], xx - yx[1]
    caja = aperture_weights(ny, nx, yx, {"kind": "box", "size": 3})
    out = np.empty((len(wave), ny, nx))
    for i, w in enumerate(wave):
        p = evaluate_psf_model(model, float(w), dy, dx)
        apcorr, _m, _r = PX.aperture_correction_from_psf(np.array([w]), {"kind": "box", "size": 3}, model,
                                                         center_yx=yx)
        # caja × apcorr = flux  ⇔  imagen = flux · p / (Σ_caja p · apcorr)
        p = p * flux[i] / (float(np.sum(p * caja)) * float(apcorr[0]))
        p[np.hypot(dy, dx) >= r_corte] = 0.0
        out[i] = p
    return out


class MeasureExposureTests(unittest.TestCase):
    """La medida de una exposición, sobre un cubo donde la respuesta se sabe."""

    def setUp(self):
        self.wave = np.linspace(6500.0, 6600.0, 5)
        self.model = moffat_doc(3.0, norm_radius=10.0)
        self.shape = (61, 61)
        self.star = (30.0, 30.0)
        self.comp = (30.37, 52.21)          # a 22 px, con fase (0.37, 0.21)
        self.flux = np.array([100.0, 120.0, 90.0, 300.0, 110.0])
        self.fondo = 5.0
        cubo = np.full((5,) + self.shape, self.fondo)
        cubo += _fuente(self.model, self.wave, self.shape, self.comp, self.flux, r_corte=7.5)
        self.cubo = cubo
        self.controles = {"box3": [(52, 30), (8, 30), (30, 8)]}

    def _mide(self, cubo=None):
        return PX.measure_exposure(self.cubo if cubo is None else cubo, self.wave, self.model,
                                   companion_yx=self.comp, star_yx=self.star, controls_yx=self.controles,
                                   apertures=[{"kind": "box", "size": 3}], annulus_bkg_px=[8.0, 14.0, 5.0])["box3"]

    def test_a_known_source_comes_back_exact(self):
        m = self._mide()
        np.testing.assert_allclose(m["obj_raw"] * m["apcorr"], self.flux, rtol=1e-10)

    def test_controls_on_a_flat_background_measure_zero(self):
        m = self._mide()
        np.testing.assert_allclose(m["ctrl_raw"], 0.0, atol=1e-9)
        self.assertEqual(m["ctrl_raw"].shape, (3, 5))

    def test_the_stamp_gives_what_the_whole_frame_gives(self):
        # El sello se recorta en el borde como las máscaras de C2: un control pegado al borde mide lo mismo que en el
        # cuadro entero.
        rng = np.random.default_rng(3)
        cubo = self.cubo + rng.normal(0.0, 1.0, self.cubo.shape)
        m = PX.measure_exposure(cubo, self.wave, self.model, companion_yx=self.comp, star_yx=self.star,
                                controls_yx={"box3": [(3, 30)]}, apertures=[{"kind": "box", "size": 3}],
                                annulus_bkg_px=[8.0, 14.0, 5.0])["box3"]
        fase = np.asarray(self.comp) - np.round(self.comp)
        q = (3 + fase[0], 30 + fase[1])
        fondo = PX.annulus_background_spectrum(cubo, q, 8.0, 14.0, exclude_yx=self.star, exclude_radius=5.0)
        flujo, n = PX.aperture_spectrum(cubo, q, {"kind": "box", "size": 3})
        np.testing.assert_allclose(m["ctrl_raw"][0], flujo - fondo * n, rtol=1e-12)


class CombineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = rng.normal(size=(4, 3, 7))
        self.p = np.array([0.1, 0.4, 0.3, 0.2])

    def test_it_is_the_weighted_mean_when_everything_is_finite(self):
        np.testing.assert_allclose(PX.combine_weighted(self.x, self.p), np.tensordot(self.p, self.x, axes=1),
                                   rtol=1e-14)

    def test_a_nan_renormalises_the_others_in_that_element_only(self):
        x = self.x.copy()
        x[1, 2, 5] = np.nan
        c = PX.combine_weighted(x, self.p)
        q = self.p[[0, 2, 3]] / self.p[[0, 2, 3]].sum()
        self.assertAlmostEqual(c[2, 5], float(q @ x[[0, 2, 3], 2, 5]), places=14)
        np.testing.assert_allclose(c[0], np.tensordot(self.p, self.x, axes=1)[0], rtol=1e-14)

    def test_an_element_with_no_finite_value_is_nan(self):
        x = self.x.copy()
        x[:, 0, 0] = np.nan
        self.assertTrue(np.isnan(PX.combine_weighted(x, self.p)[0, 0]))

    def test_weights_are_normalised_and_bad_ones_refused(self):
        self.assertAlmostEqual(float(PX.normalise([3.0, 1.0, 4.0]).sum()), 1.0, places=15)
        for malo in ([1.0, -1.0], [0.0, 0.0], [1.0, np.nan]):
            with self.assertRaises(PX.PerExposureExtractionError):
                PX.normalise(malo)


class FilterWeightTests(unittest.TestCase):
    def setUp(self):
        self.wave = 6290.0 + 1.25 * np.arange(200)
        self.err = np.full(self.wave.size, 2.0)
        self.good = np.ones(self.wave.size, dtype=bool)
        rng = np.random.default_rng(7)
        self.ctrl = rng.normal(0.0, 1.0, (20, self.wave.size)) + 50.0

    def test_it_is_one_over_the_variance(self):
        # El continuo (mediana corrida) y el filtro son lineales en la escala: controles × s → varianza × s².
        centros = [6350.0, 6400.0, 6450.0]
        var = PX.filter_band_variances(self.wave, self.err, self.good, [self.ctrl, 2 * self.ctrl, 3 * self.ctrl],
                                       centros, 2.3)
        np.testing.assert_allclose(var / var[0], [1.0, 4.0, 9.0], rtol=1e-10)
        w = PX.normalise(1.0 / var)
        np.testing.assert_allclose(w / w[0], [1.0, 0.25, 1.0 / 9.0], rtol=1e-10)

    def test_the_default_band_has_the_33_centres_of_decision_9(self):
        c = PX.filter_centers_A(PX.DEFAULT_FILTER_BANDS_A, PX.DEFAULT_FILTER_STEP_A)
        self.assertEqual(c.size, 33)
        self.assertEqual((c[0], c[16], c[17], c[-1]), (6330.0, 6522.0, 6600.0, 6780.0))
        self.assertFalse(np.any((c > 6530.0) & (c < 6600.0)))


class GeometryTests(unittest.TestCase):
    def test_the_offset_is_the_crop_that_b1_declares(self):
        qc = {"crop_bounds_per_cube": [{"y1": 15, "y2": 185, "x1": 15, "x2": 185}],
              "spatial_shifts": [{"shift_y": 0.0, "shift_x": 0.0}]}
        self.assertEqual(PX.chain_window_offset(qc, (170, 170), 200), (15, 15))

    def test_a_crop_that_is_not_the_centre_to_centre_one_stops_it(self):
        qc = {"crop_bounds_per_cube": [{"y1": 14, "y2": 184, "x1": 15, "x2": 185}]}
        with self.assertRaises(PX.PerExposureExtractionError):
            PX.chain_window_offset(qc, (170, 170), 200)

    def test_two_crops_or_a_shift_stop_it(self):
        uno = {"y1": 15, "y2": 185, "x1": 15, "x2": 185}
        for qc in ({"crop_bounds_per_cube": [uno, uno]},
                   {"crop_bounds_per_cube": [uno], "spatial_shifts": [{"shift_y": 0.3, "shift_x": 0.0}]}):
            with self.assertRaises(PX.PerExposureExtractionError):
                PX.chain_window_offset(qc, (170, 170), 200)

    def test_the_controls_are_the_ones_c2_uses(self):
        cubo = np.zeros((2, 170, 170))
        for ap in ({"kind": "box", "size": 3}, {"kind": "box", "size": 5}):
            de_c2, _s, _n = control_aperture_spectra(cubo, (85.3, 131.6), (85.0, 85.0), ap, n_controls=38,
                                                     exclude_angle_deg=25.0)
            aqui = PX.control_positions((85.3, 131.6), (85.0, 85.0), 170, 170, ap, n_controls=38,
                                        exclude_angle_deg=25.0)
            self.assertEqual(aqui, de_c2)


class ModeTests(unittest.TestCase):
    def test_without_the_knob_it_is_the_combined_cube(self):
        self.assertEqual(PX.extraction_mode({}), "combined_cube")
        self.assertEqual(PX.extraction_mode({"x01_extraction": None}), "combined_cube")

    def test_an_unknown_mode_is_an_error_not_the_default(self):
        with self.assertRaises(PX.PerExposureExtractionError):
            PX.extraction_mode({"x01_extraction": "por_exposicion"})

    def test_the_old_e4_call_refuses_the_per_exposure_mode(self):
        with self.assertRaises(PX.PerExposureExtractionError):
            X1.x01_extraction_inputs({"run_id": "x", "x01_extraction": "per_exposure"})


# ------------------------------------------------------------------ run sintético entero
CROP = 40
PAD = 4
CHAIN = 30


def _run_sintetico(root, run_id="obj", extra=None):
    """Tres exposiciones (estrella gaussiana, `test_stream_combine.make_cube`), su plan, una mezcla de PSF por
    exposición, las posiciones de la cadena (B1 recorta 30 px de la ventana de 40) y el residuo de 04b."""

    cubes = _exposures(root, [(30.2, 31.4), (29.8, 31.1), (30.1, 30.9)])
    cfg = {"perexp_dir": str(root / "cubes"), "x01_apertures": [{"kind": "box", "size": 3}],
           "x01_control_apertures": 8, "x01_annulus_bkg_px": [3.0, 5.0, 2.0], "x01_wframe": "barycentric",
           "x01_extraction": "per_exposure"}
    cfg.update(extra or {})
    run = _write_run(root, run_id, cfg)
    plan = build_stream_combine_plan([str(p) for p in cubes], run_id=run_id, output=str(root / "combined.fits"),
                                     crop_npix=CROP, pad=PAD, chunk_channels=8)
    (run / "stages" / "stream_combine_plan.json").write_text(json.dumps(plan.as_dict()), encoding="utf-8")
    obs = resolve_observation_plan(run_id, project_root=root)
    (run / "stages" / "observation_plan.json").write_text(json.dumps(obs.to_json()), encoding="utf-8")
    mezcla = {"form": "mixture", "norm_radius_px": 6.0,
              "components": [component(e.exposure_id, moffat_doc(3.0, norm_radius=6.0)) for e in obs.exposures]}
    (run / "stages" / "psf_model_mixture.json").write_text(json.dumps(mezcla), encoding="utf-8")
    (run / "stages" / "stage01c_qc.json").write_text(json.dumps({
        "primary": {"pos_yx": [15.0, 15.0]}, "companion": {"pos_yx": [15.2, 23.3]}}), encoding="utf-8")
    off = CROP // 2 - CHAIN // 2
    (run / "stages" / "stage01_qc.json").write_text(json.dumps({
        "crop_bounds_per_cube": [{"cube_index": 0, "y1": off, "y2": off + CHAIN, "x1": off, "x2": off + CHAIN}],
        "spatial_shifts": [{"cube_index": 0, "shift_y": 0.0, "shift_x": 0.0}]}), encoding="utf-8")
    nz = int(obs.plan.wavelength["n_channels"])
    wave = 6200.0 + 1.25 * np.arange(nz)
    fits.HDUList([fits.PrimaryHDU(np.zeros((nz, CHAIN, CHAIN), dtype=np.float32)),
                  fits.ImageHDU(wave, name="WAVELENGTH")]).writeto(run / "stages" / "cube_residual_local_object.fits")
    return run, obs


class EndToEndTests(unittest.TestCase):
    """La etapa C2 entera en modo por exposición, contra un run sintético."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _corre(self, **extra):
        return X1.run_stage_x01("obj", project_root=self.root, overrides=extra or None)

    def test_it_writes_the_products_of_c2_and_says_how(self):
        run, obs = _run_sintetico(self.root)
        out = self._corre()
        st = run / "stages"
        for nombre in ("spec_aperture_object.fits", "spec_aperture_object_box3.fits", "spec_aperture_controls.npz",
                       "spec_aperture_qc.json"):
            self.assertTrue((st / nombre).exists(), nombre)
        spec = SpectrumProduct.read(st / "spec_aperture_object.fits")
        spec.validate()
        self.assertEqual(spec.header["EXTRMODE"], "per_exposure")
        self.assertEqual(int(spec.header["NEXP"]), 3)
        self.assertEqual(spec.header["ERRMODE"], "empirical")
        np.testing.assert_array_equal(spec.flux_err, spec.flux_err_emp)
        z = np.load(st / "spec_aperture_controls.npz")
        self.assertEqual(str(z["extraction_mode"]), "per_exposure")
        ex = out["qc"]["extraction"]
        self.assertEqual(ex["n_exposures"], 3)
        self.assertEqual(ex["chain_to_window_offset_yx"], [5, 5])
        self.assertEqual(z["control_spectra"].shape[0], ex["n_controls"]["box3"])
        self.assertAlmostEqual(sum(ex["weights"]["weights"].values()), 1.0, places=12)
        self.assertEqual(ex["weights"]["law"], "plan")

    def test_an_excluded_exposure_does_not_enter(self):
        run, obs = _run_sintetico(self.root)
        fuera = obs.exposures[1].exposure_id
        a = self._corre(x01_perexp_exclude=[fuera])
        flujo_a = SpectrumProduct.read(run / "stages" / "spec_aperture_object.fits").flux
        self.assertEqual(a["qc"]["extraction"]["excluded"], [fuera])
        self.assertNotIn(fuera, a["qc"]["extraction"]["weights"]["weights"])
        with fits.open(obs.exposures[1].file, mode="update") as h:
            h["DATA"].data = h["DATA"].data * 7.0 + 3.0
        self._corre(x01_perexp_exclude=[fuera])
        flujo_b = SpectrumProduct.read(run / "stages" / "spec_aperture_object.fits").flux
        np.testing.assert_array_equal(flujo_a, flujo_b)

    def test_a_typo_in_the_exclusion_list_is_refused(self):
        _run_sintetico(self.root)
        with self.assertRaises(PX.PerExposureExtractionError):
            self._corre(x01_perexp_exclude=["2022-08-29_MUSE.no-existe"])

    def test_explicit_weights_must_name_exactly_the_exposures_used(self):
        run, obs = _run_sintetico(self.root)
        ids = [e.exposure_id for e in obs.exposures]
        out = self._corre(x01_perexp_weight_law="explicit", x01_perexp_weights={ids[0]: 1.0, ids[1]: 3.0, ids[2]: 0.0})
        w = out["qc"]["extraction"]["weights"]["weights"]
        self.assertEqual((w[ids[0]], w[ids[1]], w[ids[2]]), (0.25, 0.75, 0.0))
        with self.assertRaises(PX.PerExposureExtractionError):
            self._corre(x01_perexp_weight_law="explicit", x01_perexp_weights={ids[0]: 1.0})

    def test_filter_band_without_a_reference_is_refused_by_name(self):
        _run_sintetico(self.root)
        with self.assertRaisesRegex(PX.PerExposureExtractionError, "x01_perexp_filter_reference"):
            self._corre(x01_perexp_weight_law="filter_band")

    def test_stat_errors_are_refused(self):
        _run_sintetico(self.root)
        with self.assertRaises(PX.PerExposureExtractionError):
            self._corre(x01_error_mode="stat")

    def test_without_the_knob_the_stage_does_what_it_did(self):
        run, _obs = _run_sintetico(self.root, extra={"x01_extraction": None})
        out = self._corre()
        self.assertNotIn("extraction", out["qc"])
        self.assertNotIn("extraction_mode", np.load(run / "stages" / "spec_aperture_controls.npz").files)


# ------------------------------------------------------------------ datos reales: el ensayo
def _salida(obj):
    return {Path(f).stem[len(obj) + 1:]: f for f in sorted(glob.glob(str(ENSAYO / "salida" / f"{obj}_*.npz")))}


def _clave(exposure_id):
    return exposure_id.replace(":", "")


@pytest.mark.external_data
@pytest.mark.slow
@requiere_ensayo
class RehearsalMeasurementTests(unittest.TestCase):
    """La medida de C2 por exposición contra la del ensayo, exposición a exposición (`respuesta.py`, `obj`, `ctrl`)."""

    def _prepara(self, obj):
        run = RUN_DEL_ENSAYO[obj]
        cfg = X1.stage_x01_config_from_run(run, project_root=raiz_proyecto())
        paths = X1.stage_x01_paths(run, raiz_proyecto())
        cubo, wave, good, bad, _p, _b = X1._load_residual_cube(paths, cfg)
        forma = cubo.shape[1:]
        del cubo
        obs = resolve_observation_plan(run, project_root=raiz_proyecto(),
                                       plan_json=paths["paths"].stage_dir / "observation_plan.json")
        geo, _ = PX._geometry(paths, cfg, obs.plan, forma)
        return run, cfg, paths, wave, obs, geo

    def _compara(self, obj, cuales):
        from musepipe.growth_curve import resolve_flux_convention
        from musepipe.io import read_json
        from musepipe.stages.stage_e01_perobs import load_aligned_exposure
        from musepipe.stages.stage_e01b_perobs_subtract import models_by_exposure

        run, cfg, paths, wave_chain, obs, geo = self._prepara(obj)
        st = paths["paths"].stage_dir
        modelos = models_by_exposure(read_json(st / "psf_model_mixture.json"))
        gc, _c = resolve_flux_convention(cfg, st, knob="x01_flux_convention")
        salida = _salida(obj)
        for e in cuales(obs.exposures):
            cubo, _s, wave = load_aligned_exposure(e, obs.plan)
            del _s
            m = PX.measure_exposure(cubo, wave, modelos[e.exposure_id], companion_yx=geo.companion_window_yx,
                                    star_yx=geo.primary_window_yx, controls_yx=geo.controls_window_yx,
                                    apertures=cfg["x01_apertures"], annulus_bkg_px=cfg.get("x01_annulus_bkg_px",
                                                                                         [8.0, 14.0, 30.0]),
                                    growth_curve=gc)["box3"]
            z = np.load(salida[_clave(e.exposure_id)])
            den = float(np.nanmax(np.abs(z["obj"])))
            with self.subTest(exposicion=e.exposure_id):
                np.testing.assert_array_equal(np.isnan(m["obj_raw"]), np.isnan(z["obj"]))
                self.assertLessEqual(float(np.nanmax(np.abs(m["obj_raw"] * m["apcorr"] - z["obj"]))) / den, 1e-6)
                self.assertLessEqual(
                    float(np.nanmax(np.abs(m["ctrl_raw"] * m["apcorr"][None] - z["ctrl"]))) / den, 1e-6)
                np.testing.assert_allclose(m["apcorr"], z["apcorr"], rtol=1e-12)
                self.assertLessEqual(float(np.max(np.abs(wave - wave_chain))), PX.MAX_DWAVE_EXPOSURE_A)

    def test_the_controls_are_the_33_of_the_rehearsal(self):
        for obj in RUN_DEL_ENSAYO:
            if not (P5_FONDO / f"cubo_{obj}.npz").exists():
                self.skipTest(f"sin {P5_FONDO}/cubo_{obj}.npz (define MUSE_P5_FONDO)")
            _r, _c, _p, _w, _o, geo = self._prepara(obj)
            with self.subTest(obj=obj):
                np.testing.assert_array_equal(np.asarray(geo.controls_chain_yx["box3"]),
                                              np.load(P5_FONDO / f"cubo_{obj}.npz")["controles"])
                self.assertEqual(len(geo.controls_chain_yx["box3"]), 33)

    def test_roxs42bb_first_exposure(self):
        self._compara("ROXs42Bb", lambda exps: exps[:1])

    def test_roxs12b_first_exposure_of_each_night(self):
        def primeras(exps):
            vistas, out = set(), []
            for e in exps:
                noche = e.exposure_id.split("_")[0]
                if noche not in vistas:
                    vistas.add(noche)
                    out.append(e)
            return out
        self._compara("ROXs12b", primeras)


def _hcentro(obj):
    import csv
    run = RUN_DEL_ENSAYO[obj]
    with open(raiz_proyecto() / "runs" / run / "tables" / "halpha_detection_by_method.csv") as f:
        return float(next(q for q in csv.DictReader(f) if q["method"] == "aperture")["peak_wave_lsf1_A"])


@pytest.mark.external_data
@pytest.mark.slow
@requiere_ensayo
class RehearsalCombinationTests(unittest.TestCase):
    """Combinación y pesos sobre las medidas del ensayo: `sin_dividir` y las cifras de los prototipos."""

    def test_the_combination_is_sin_dividir(self):
        for obj in RUN_DEL_ENSAYO:
            e = np.load(ENSAYO / f"ensayo_{obj}.npz", allow_pickle=True)
            fs = sorted(glob.glob(str(ENSAYO / "salida" / f"{obj}_*.npz")))   # el orden de `arma.py`
            X = [np.vstack([np.load(f)["obj"][None], np.load(f)["ctrl"]]) for f in fs]
            usadas = e["pesos"] > 0
            c = PX.combine_weighted([x for x, u in zip(X, usadas) if u], PX.normalise(e["pesos"][usadas]))
            ref = e["sin_dividir"]
            with self.subTest(obj=obj):
                np.testing.assert_array_equal(np.isnan(c), np.isnan(ref))
                self.assertLessEqual(float(np.nanmax(np.abs(c - ref))) / float(np.nanmax(np.abs(ref[0]))), 1e-6)

    def test_the_plan_law_is_the_time_weights_of_roxs42bb(self):
        run = RUN_DEL_ENSAYO["ROXs42Bb"]
        obs = resolve_observation_plan(run, project_root=raiz_proyecto(),
                                       plan_json=raiz_proyecto() / "runs" / run / "stages" / "observation_plan.json")
        e = np.load(ENSAYO / "ensayo_ROXs42Bb.npz", allow_pickle=True)
        claves = [Path(f).stem[len("ROXs42Bb_"):] for f in sorted(glob.glob(str(ENSAYO / "salida" / "ROXs42Bb_*.npz")))]
        por_id = {_clave(x.exposure_id): float(x.weight) for x in obs.exposures}
        np.testing.assert_allclose(PX.normalise([por_id[k] for k in claves]), e["pesos"], rtol=1e-12)

    def _filtro_12b(self):
        from musepipe.spectral import continuum_running_median, standard_line_free_mask
        from musepipe.stages import stage_h01_detect as h1
        from musepipe.stages import stage_x11_calibrate as x11

        run = RUN_DEL_ENSAYO["ROXs12b"]
        st = raiz_proyecto() / "runs" / run / "stages"
        wave_chain = np.asarray(fits.getdata(st / "spec_aperture_object.fits", "SPECTRUM")["wave_A"], float)
        ref = st / "spec_calibrated_aperture_object.fits"
        w0, e0, good, _dw = PX.load_filter_reference(ref, wave_chain)
        t = fits.getdata(ref, "SPECTRUM")
        f0, fl = np.asarray(t["flux"], float), np.asarray(t["flags"], int)
        base = np.isfinite(f0) & ((fl & x11.BAD_CONTINUUM_FLAGS) == 0)
        lo, hi = PX.DEFAULT_FILTER_WINDOW_A
        v = np.flatnonzero((wave_chain >= lo) & (wave_chain <= hi))
        k = slice(int(v[0]), int(v[-1]) + 1)
        self.assertEqual(v.size, 440)
        salida = _salida("ROXs12b")
        nombres = list(salida)
        Z = [np.load(salida[n]) for n in nombres]
        cen = _hcentro("ROXs12b")

        def h_obj(z):   # el filtro de E1 sobre el compañero, como lo midieron los prototipos
            x = z["obj"][k]
            r = x - continuum_running_median(w0[k], x, standard_line_free_mask(w0[k], base[k]), window_A=80.0,
                                             min_pixels=15)
            return h1.matched_filter_point(w0[k], r, e0[k], cen, LSF_PROTOTIPOS_A, good[k])[0]

        def h_ctrl(z):
            res = h1._control_residuals(w0[k], z["ctrl"][:, k], good[k])
            return np.array([h1.matched_filter_point(w0[k], r, e0[k], cen, LSF_PROTOTIPOS_A, good[k])[0] for r in res])

        return nombres, Z, (w0[k], e0[k], good[k]), k, cen, h_obj, h_ctrl

    def test_halpha_weights_with_the_27_give_v0b(self):
        nombres, Z, (w, e, g), k, cen, h_obj, _h = self._filtro_12b()
        var = PX.filter_band_variances(w, e, g, [z["ctrl"][:, k] for z in Z], [cen], LSF_PROTOTIPOS_A)
        p = PX.normalise(1.0 / var)
        self.assertEqual(len(Z), 27)
        self.assertAlmostEqual(float(p @ np.array([h_obj(z) for z in Z])), V0B_HALPHA_27, delta=0.05)

    def test_neighbouring_band_weights_with_the_26_give_the_numbers_of_decision_9(self):
        nombres, Z, (w, e, g), k, _cen, h_obj, h_ctrl = self._filtro_12b()
        usadas = [i for i, n in enumerate(nombres) if n != _clave(FUERA_12B)]
        self.assertEqual(len(usadas), 26)
        centros = PX.filter_centers_A(PX.DEFAULT_FILTER_BANDS_A, PX.DEFAULT_FILTER_STEP_A)
        var = PX.filter_band_variances(w, e, g, [Z[i]["ctrl"][:, k] for i in usadas], centros, LSF_PROTOTIPOS_A)
        p = PX.normalise(1.0 / var)
        H = float(p @ np.array([h_obj(Z[i]) for i in usadas]))
        SD = float(np.std(p @ np.array([h_ctrl(Z[i]) for i in usadas]), ddof=1))
        mala = np.array([nombres[i].startswith("2022-08-31_") for i in usadas])
        self.assertAlmostEqual(H, VECINA_26_H, delta=0.05)
        self.assertAlmostEqual(SD, VECINA_26_SD, delta=0.05)
        self.assertAlmostEqual(100.0 * float(p[mala].sum()), VECINA_26_NOCHE_MALA_PCT, delta=0.005)


if __name__ == "__main__":
    unittest.main()
