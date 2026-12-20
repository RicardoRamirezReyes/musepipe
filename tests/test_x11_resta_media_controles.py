"""D2 resta la media de los controles calibrados (cambio 4 de la re-corrida final, 19-12).

Plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3 fila 4; decisiones
f, 3 y 4 del autor, 18-12). Con `x11_subtract_control_mean = ["aperture"]` D2:

* le resta al compañero, canal a canal, la media de sus controles calibrados, antes del continuo y
  de los sistematicos;
* suma en cuadratura el error de esa media (SD/sqrt(n), suavizado como `flux_err_stat`);
* a cada control le resta la media de los OTROS n - 1, para que objeto y controles lleven el mismo
  tratamiento.

Lo que se fija aqui: un desplazamiento comun a todo se va exacto; la media de los controles
resultantes es 0; su dispersion entre controles sube exactamente n/(n - 1); con ruido blanco el
ruido del compañero sube como sqrt(1 + 1/n); sin el knob, el producto de siempre; y, con los runs
del ensayo del 17-12, el compañero restado sale igual al bit que `ensc` de los lotes del cero del
fondo (17-12, ROXs 42B b) y de la noche del 18-12 (los dos objetos).
"""
import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from musepipe.io import load_calibrated_controls
from musepipe.stages import stage_x11_calibrate as X11
from musepipe.stages.stage_x11_calibrate import (
    _RAW_CONTROL_NPZ,
    ControlMeanSubtractionError,
    compute_stage_x11_products,
    control_mean_methods,
    stage_x11_config_from_run,
    stage_x11_paths,
    subtract_control_mean,
    write_stage_x11_products,
)
from tests.test_x11_spectra_table import METHOD_KEYS, _product

N_CTRL = 33


def _controles(rng, n_wave, *, n=N_CTRL, sesgo=0.0):
    return rng.normal(0.0, 1.0, size=(n, n_wave)) + sesgo


class KnobTests(unittest.TestCase):
    def test_absent_is_off(self):
        self.assertEqual(control_mean_methods({}), ())
        self.assertEqual(control_mean_methods({"x11_subtract_control_mean": None}), ())

    def test_a_list_of_methods(self):
        self.assertEqual(control_mean_methods({"x11_subtract_control_mean": ["aperture"]}), ("aperture",))
        self.assertEqual(control_mean_methods({"x11_subtract_control_mean": []}), ())

    def test_anything_else_is_an_error_not_a_silent_off(self):
        for malo in ("aperture", True, 1, {"aperture": True}, ["apertura"], ["aperture", "aperture"]):
            with self.subTest(valor=malo), self.assertRaises(ControlMeanSubtractionError):
                control_mean_methods({"x11_subtract_control_mean": malo})


class SubtractControlMeanTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.c = _controles(self.rng, 400, sesgo=np.linspace(-3.0, 5.0, 400))

    def test_the_mean_is_nanmean_like_the_prototype(self):
        cm = subtract_control_mean(self.c)
        np.testing.assert_array_equal(cm.mean, np.nanmean(self.c, axis=0))
        np.testing.assert_array_equal(cm.n_controls, np.full(400, N_CTRL))

    def test_the_resulting_controls_have_zero_mean(self):
        cm = subtract_control_mean(self.c)
        self.assertLess(np.max(np.abs(cm.controls.mean(axis=0))), 1e-13)

    def test_their_dispersion_across_controls_rises_exactly_n_over_n_minus_1(self):
        # S/(n - 1) es comun a los n: la dispersion ENTRE controles sube n/(n - 1), no su raiz.
        cm = subtract_control_mean(self.c)
        ratio = cm.controls.std(axis=0, ddof=1) / self.c.std(axis=0, ddof=1)
        np.testing.assert_allclose(ratio, N_CTRL / (N_CTRL - 1), rtol=1e-12)

    def test_a_common_offset_cancels_exactly(self):
        d = self.rng.normal(0.0, 50.0, 400)
        a, b = subtract_control_mean(self.c), subtract_control_mean(self.c + d)
        np.testing.assert_allclose(b.mean - a.mean, d, rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.controls, a.controls, rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.mean_err, a.mean_err, rtol=0, atol=1e-12)

    def test_the_error_is_sd_over_sqrt_n_smoothed_like_flux_err_stat(self):
        cm = subtract_control_mean(self.c, smooth_channels=21)
        bruto = self.c.std(axis=0, ddof=1) / np.sqrt(N_CTRL)
        np.testing.assert_allclose(cm.mean_err_unsmoothed, bruto, rtol=1e-12)
        np.testing.assert_allclose(cm.mean_err, X11.median_filter_1d(bruto, 21), rtol=1e-12)

    def test_a_nan_control_drops_out_of_its_channel_only(self):
        c = self.c.copy()
        c[5, 10] = np.nan
        cm = subtract_control_mean(c)
        self.assertEqual(int(cm.n_controls[10]), N_CTRL - 1)
        self.assertTrue(np.isnan(cm.controls[5, 10]))
        finitos = np.delete(c[:, 10], 5)  # los 32 que quedan en el canal
        esperado = c[7, 10] - (finitos.sum() - c[7, 10]) / (N_CTRL - 2)
        self.assertAlmostEqual(cm.controls[7, 10], esperado, places=12)
        self.assertLess(abs(np.nanmean(cm.controls[:, 10])), 1e-13)

    def test_fewer_than_two_controls_leave_no_error(self):
        c = self.c.copy()
        c[1:, 3] = np.nan
        cm = subtract_control_mean(c)
        self.assertTrue(np.isnan(cm.mean_err_unsmoothed[3]))
        self.assertTrue(np.all(np.isnan(cm.controls[:, 3])))
        self.assertEqual(cm.mean[3], c[0, 3])

    def test_shape_is_checked(self):
        for malo in (np.zeros(10), np.zeros((1, 10))):
            with self.subTest(shape=malo.shape), self.assertRaises(ControlMeanSubtractionError):
                subtract_control_mean(malo)


class WhiteNoiseTests(unittest.TestCase):
    """Con ruido blanco: el compañero +sqrt(1 + 1/n), cada control +sqrt(1 + 1/(n - 1))."""

    def test_noise_of_the_companion_and_of_each_control(self):
        rng = np.random.default_rng(18)
        m = 400_000  # realizaciones (canales independientes)
        c = rng.normal(0.0, 1.0, size=(N_CTRL, m))
        obj = rng.normal(0.0, 1.0, size=m)
        cm = subtract_control_mean(c, smooth_channels=1)
        var_obj = np.var(obj - cm.mean)
        var_ctrl = np.var(cm.controls)  # sobre controles y realizaciones
        # error de una varianza con m valores: sqrt(2/m) = 0.0022; margen de 4 sigma
        self.assertAlmostEqual(var_obj, 1.0 + 1.0 / N_CTRL, delta=4 * np.sqrt(2.0 / m))
        self.assertAlmostEqual(var_ctrl, 1.0 + 1.0 / (N_CTRL - 1), delta=4 * np.sqrt(2.0 / (m * N_CTRL)) * 3)
        # sin la resta, el compañero estaria en 1: la diferencia (0.030) es > 10 sigma
        self.assertGreater(var_obj - 1.0, 10 * np.sqrt(2.0 / m))
        # el error declarado de la media es el que tiene: 1/sqrt(n) en mediana
        self.assertAlmostEqual(float(np.median(cm.mean_err_unsmoothed)) * np.sqrt(N_CTRL), 1.0, delta=0.02)


class D2StageTests(unittest.TestCase):
    """La etapa: con el knob, sin el, y con una escala de flujo distinta de 1."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_id = "synthetic_x11_resta"
        self.paths = stage_x11_paths(self.run_id, project_root=self.root)
        self.paths["paths"].ensure_base_dirs()
        self.stage_dir = self.paths["spec_final_object"].parent
        self._qc(scale=2.0)
        self.base = {"run_id": self.run_id, "project_root": str(self.root), "x11_canonical_method": "aperture"}
        rng = np.random.default_rng(19)
        self.n_wave = _product("aperture").wave_A.size
        self.sesgo = np.linspace(-2.0, 4.0, self.n_wave)
        for method, key in METHOD_KEYS.items():
            _product(method).write(self.paths[key])
            np.savez(self.stage_dir / _RAW_CONTROL_NPZ[method],
                     control_spectra=_controles(rng, self.n_wave, sesgo=self.sesgo))

    def tearDown(self):
        self.tmp.cleanup()

    def _qc(self, *, scale):
        self.paths["stage00q_qc_json"].write_text(json.dumps({
            "stage": "00q_cube_qc", "run_id": self.run_id,
            "cube": {"wavelength_frame": "barycentric", "vbary_kms": 4.0},
            "m1_wavelength": {"status": "green", "offset_median_A": 0.0},
            "m3_flux": {"status": "green", "scale_factor": scale},
        }), encoding="utf-8")

    def _run(self, **knobs):
        return compute_stage_x11_products({**self.base, **knobs}, self.paths)

    def _col(self, product, method, name):
        p = product.calibrated[method].product
        return np.asarray(p.flux if name == "flux" else p.extra_columns[name], dtype=np.float64)

    def test_off_and_empty_list_are_the_same_and_add_nothing(self):
        a, b = self._run(), self._run(x11_subtract_control_mean=[])
        for method in METHOD_KEYS:
            pa, pb = a.calibrated[method].product, b.calibrated[method].product
            np.testing.assert_array_equal(pa.flux, pb.flux)
            self.assertEqual(set(pa.extra_columns), set(pb.extra_columns))
            self.assertNotIn("control_mean", pa.extra_columns)
            self.assertNotIn("CTRLSUB", pa.header)
            np.testing.assert_array_equal(a.controls[method], b.controls[method])
        self.assertIsInstance(a.qc["control_mean_subtraction"], str)
        self.assertNotIn("control_mean", [r["term"] for r in a.qc["error_budget"]])

    def test_on_subtracts_the_calibrated_mean_and_only_from_the_listed_method(self):
        off, on = self._run(), self._run(x11_subtract_control_mean=["aperture"])
        ctrl_cal = off.controls["aperture"]  # ya por la escala (2.0)
        np.testing.assert_array_equal(
            self._col(on, "aperture", "flux"), self._col(off, "aperture", "flux") - np.nanmean(ctrl_cal, axis=0)
        )
        for method in METHOD_KEYS:
            if method == "aperture":
                continue
            with self.subTest(method=method):
                for name in ("flux", "flux_err_stat", "flux_err_total", "cont_runmed"):
                    np.testing.assert_array_equal(self._col(on, method, name), self._col(off, method, name))
                np.testing.assert_array_equal(on.controls[method], off.controls[method])

    def test_the_error_of_the_mean_goes_in_quadrature_into_stat_and_total(self):
        off, on = self._run(), self._run(x11_subtract_control_mean=["aperture"])
        err = self._col(on, "aperture", "err_control_mean")
        stat0, stat1 = self._col(off, "aperture", "flux_err_stat"), self._col(on, "aperture", "flux_err_stat")
        np.testing.assert_allclose(stat1, np.sqrt(stat0**2 + err**2), rtol=1e-14)
        # la escala de flujo (2.0) va en los controles, y por tanto en el error de su media
        bruto = np.nanstd(off.controls["aperture"], axis=0, ddof=1) / np.sqrt(N_CTRL)
        np.testing.assert_allclose(err, X11.median_filter_1d(bruto, 21), rtol=1e-12)
        p = on.calibrated["aperture"].product
        sys2 = sum(self._col(on, "aperture", k) ** 2 for k in ("sys_fluxcal", "sys_psf", "sys_sky", "sys_telluric"))
        np.testing.assert_allclose(np.asarray(p.flux_err), np.sqrt(stat1**2 + sys2), rtol=1e-14)
        filas = {r["term"]: r for r in on.qc["error_budget"]}
        self.assertIn("control_mean", filas)
        self.assertIn("err_control_mean", filas["stat"]["source"])

    def test_the_controls_are_each_minus_the_others_and_the_bias_is_gone(self):
        off, on = self._run(), self._run(x11_subtract_control_mean=["aperture"])
        c0, c1 = off.controls["aperture"], on.controls["aperture"]
        n = c0.shape[0]
        np.testing.assert_allclose(c1, c0 - (c0.sum(axis=0) - c0) / (n - 1), rtol=1e-13, atol=1e-13)
        self.assertLess(np.max(np.abs(c1.mean(axis=0))), 1e-12)
        # el sesgo de continuo de los controles ya no esta: el de aperture sale ~0, el de los otros no
        self.assertLess(np.nanmax(np.abs(self._col(on, "aperture", "continuum_bias"))), 1e-12)
        self.assertGreater(np.nanmax(np.abs(self._col(on, "lpm", "continuum_bias"))), 1.0)
        bloque = on.qc["control_mean_subtraction"]["by_method"]["aperture"]
        self.assertAlmostEqual(bloque["controls_dispersion_ratio_median"], n / (n - 1), places=12)
        self.assertEqual(bloque["n_controls_max"], n)

    def test_a_common_offset_in_object_and_controls_leaves_the_product_unchanged(self):
        a = self._run(x11_subtract_control_mean=["aperture"])
        d = np.linspace(5.0, -7.0, self.n_wave) + 3.0 * np.sin(np.arange(self.n_wave) / 7.0)
        prod = _product("aperture")
        prod = dataclasses.replace(prod, flux=np.asarray(prod.flux) + d)
        prod.write(self.paths["spec_aperture_object"], overwrite=True)
        npz = self.stage_dir / _RAW_CONTROL_NPZ["aperture"]
        with np.load(npz) as z:
            c = np.asarray(z["control_spectra"])
        np.savez(npz, control_spectra=c + d)
        b = self._run(x11_subtract_control_mean=["aperture"])
        for name in ("flux", "flux_err_stat", "cont_runmed", "sys_psf"):
            with self.subTest(columna=name):
                np.testing.assert_allclose(self._col(b, "aperture", name), self._col(a, "aperture", name),
                                           rtol=0, atol=1e-11)
        np.testing.assert_allclose(b.controls["aperture"], a.controls["aperture"], rtol=0, atol=1e-11)

    def test_written_products_carry_the_subtraction_and_pass_the_readers_guard(self):
        on = self._run(x11_subtract_control_mean=["aperture"])
        write_stage_x11_products(on, self.base, self.paths)
        npz = self.stage_dir / "spec_calibrated_aperture_controls.npz"
        leidos = load_calibrated_controls(npz, object_path=self.paths["spec_calibrated_aperture_object"])
        np.testing.assert_array_equal(leidos, on.controls["aperture"])
        with np.load(npz) as z:
            self.assertTrue(bool(z["control_mean_subtracted"]))
            np.testing.assert_array_equal(z["control_mean"], on.control_mean["aperture"].mean)
            np.testing.assert_array_equal(z["control_spectra_before_mean_subtraction"],
                                          on.control_mean["aperture"].controls_before)
        with np.load(self.stage_dir / "spec_calibrated_lpm_controls.npz") as z:
            self.assertNotIn("control_mean_subtracted", z.files)
        with fits.open(self.paths["spec_final_object"]) as h:
            self.assertTrue(h["SPECTRUM"].header["CTRLSUB"])
            self.assertIn("err_control_mean", h["SPECTRUM"].columns.names)
        qc = json.loads(self.paths["stage_x11_qc_json"].read_text())
        self.assertEqual(qc["control_mean_subtraction"]["methods"], ["aperture"])

    def test_missing_controls_or_holes_are_errors(self):
        (self.stage_dir / _RAW_CONTROL_NPZ["sgf"]).unlink()
        with self.assertRaisesRegex(ControlMeanSubtractionError, "no tiene controles"):
            self._run(x11_subtract_control_mean=["sgf"])
        npz = self.stage_dir / _RAW_CONTROL_NPZ["aperture"]
        with np.load(npz) as z:
            c = np.asarray(z["control_spectra"])
        c[1:, 40] = np.nan
        np.savez(npz, control_spectra=c)
        with self.assertRaisesRegex(ControlMeanSubtractionError, "menos de 2 controles"):
            self._run(x11_subtract_control_mean=["aperture"])


# --------------------------------------------------------------------------------------------
# Con los runs del ensayo del 17-12 (raiz espejo de D2) y los espectros `ensc` de los dos lotes
RUN_DEL_ENSAYO = {"ROXs12b": "ROXs12b_sin270_20261115", "ROXs42Bb": "ROXs42Bb_sinbanda_20261111"}
ENSAYO = Path(os.environ.get("MUSE_ENSAYO_RECORRIDA", "~/muse_noche_20261217_ensayo")).expanduser()
LOTE_CERO = Path(os.environ.get("MUSE_LOTE_CERO_42BB", "~/muse_lote_20261217_cero42bb")).expanduser()
LOTE_CERO_RESTO = Path(os.environ.get("MUSE_LOTE_CERO_RESTO", "~/muse_noche_20261218_cero_resto")).expanduser()


def _hay_datos():
    raiz = ENSAYO / "raiz_ensayo"
    for r in RUN_DEL_ENSAYO.values():
        if not (raiz / "runs" / r / "stages" / "spec_final_object.fits").exists():
            return False, f"sin {raiz}/runs/{r} (define MUSE_ENSAYO_RECORRIDA)"
        if not (LOTE_CERO_RESTO / "espectros" / f"ensc_{r}.fits").exists():
            return False, f"sin ensc_{r}.fits en {LOTE_CERO_RESTO} (define MUSE_LOTE_CERO_RESTO)"
    if not (LOTE_CERO / "espectros" / "ensc.fits").exists():
        return False, f"sin {LOTE_CERO}/espectros/ensc.fits (define MUSE_LOTE_CERO_42BB)"
    return True, ""


_OK, _MOTIVO = _hay_datos()


@pytest.mark.external_data
@pytest.mark.slow
@unittest.skipUnless(_OK, _MOTIVO)
class RehearsalTests(unittest.TestCase):
    """Solo calcula (D2 no escribe nada aqui): la raiz del ensayo no se toca."""

    @classmethod
    def setUpClass(cls):
        cls.raiz = ENSAYO / "raiz_ensayo"
        cls.res = {}
        for obj, r in RUN_DEL_ENSAYO.items():
            cfg = stage_x11_config_from_run(r, project_root=cls.raiz)
            off = compute_stage_x11_products(cfg)
            on = compute_stage_x11_products({**cfg, "x11_subtract_control_mean": ["aperture"]})
            cls.res[obj] = (r, off, on)

    def test_without_the_knob_d2_gives_the_product_on_disk(self):
        for obj, (r, off, _on) in self.res.items():
            disco = fits.getdata(self.raiz / "runs" / r / "stages" / "spec_final_object.fits", "SPECTRUM")
            p = off.calibrated[off.canonical_method].product
            self.assertEqual(off.canonical_method, "aperture")
            cols = {"flux": p.flux, "flux_err": p.flux_err, "wave_A": p.wave_A, **p.extra_columns}
            for name in disco.names:
                if name in cols:
                    with self.subTest(objeto=obj, columna=name):
                        np.testing.assert_array_equal(np.asarray(cols[name], np.float64),
                                                      np.asarray(disco[name], np.float64))

    def test_the_subtracted_companion_is_ensc_to_the_bit(self):
        refs = {obj: [LOTE_CERO_RESTO / "espectros" / f"ensc_{r}.fits"] for obj, r in RUN_DEL_ENSAYO.items()}
        refs["ROXs42Bb"].append(LOTE_CERO / "espectros" / "ensc.fits")
        for obj, (_r, _off, on) in self.res.items():
            flux = np.asarray(on.calibrated["aperture"].product.flux, np.float64)
            for ref in refs[obj]:
                with self.subTest(objeto=obj, referencia=ref.name):
                    np.testing.assert_array_equal(flux, np.asarray(fits.getdata(ref, "SPECTRUM")["flux"], np.float64))

    def test_invariants_on_the_real_controls(self):
        for obj, (_r, off, on) in self.res.items():
            with self.subTest(objeto=obj):
                c0, c1 = off.controls["aperture"], on.controls["aperture"]
                self.assertEqual(c0.shape[0], N_CTRL)
                sd = np.nanstd(c0, axis=0, ddof=1)
                ok = np.isfinite(sd) & (sd > 0)
                self.assertLess(np.nanmax(np.abs(np.nanmean(c1, axis=0)[ok]) / sd[ok]), 1e-12)
                bloque = on.qc["control_mean_subtraction"]["by_method"]["aperture"]
                self.assertAlmostEqual(bloque["controls_dispersion_ratio_median"], N_CTRL / (N_CTRL - 1), places=10)
                # el error de la media sube el estadistico; poco (el plan: ~2 %), nunca lo baja
                self.assertGreater(bloque["flux_err_stat_increase_median"], 0.0)
                self.assertLess(bloque["flux_err_stat_increase_median"], 0.05)
                # los otros cinco esquemas, como sin el knob (decision 8, A2)
                for method in METHOD_KEYS:
                    if method != "aperture":
                        np.testing.assert_array_equal(on.calibrated[method].product.flux,
                                                      off.calibrated[method].product.flux)


if __name__ == "__main__":
    unittest.main()
