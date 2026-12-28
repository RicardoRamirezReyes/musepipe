"""G1 con los controles del método canónico (cambio 14 de la re-corrida final, 2026-12-21).

G1 (`scripts/run_g1.py`) sacaba la covarianza espectral siempre de `spec_psffit_controls.npz`, y G3 la lee del npz que
G1 escribe (`musepipe/models/observed.py`). Con Aperture como método canónico (decisión 1 del autor, 18-12), la
covarianza tiene que salir de los controles de Aperture. G1 corre antes que D1 y D2, así que el canónico sale del
config del run (`x11_canonical_method`, luego `canonical_method`); sin ninguna de las dos, psffit, como siempre.

Medido aparte (`~/muse_sesion_20261221/cambio14/mide_g1.py`, en memoria): con psffit, el npz de G1 de los runs del
paper sale al bit; n_eff/n 0.729/0.687 con psffit, 0.740/0.697 con Aperture del cubo.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from musepipe.covariance import spectral_covariance_blocks
from tests._datos import carga_script

G1 = carga_script("run_g1")

N_CANALES = 400


def _controles(n, semilla, ancho=1):
    """n controles de ruido gaussiano; con ancho > 1, promedio móvil (canales correlacionados)."""
    rng = np.random.default_rng(semilla)
    x = rng.normal(size=(n, N_CANALES + ancho - 1))
    if ancho > 1:
        k = np.ones(ancho) / ancho
        x = np.array([np.convolve(f, k, mode="valid") for f in x])
    return x


def _run_falso(tmp, config_extra=None, mascara=None):
    """Un run mínimo con lo que G1 lee: config, controles de psffit (33) y de aperture (30, correlacionados), el
    cubo de B2 para la inflación espacial y la tabla de E4."""
    run = Path(tmp) / "runs" / "RUN_X"
    st, tb = run / "stages", run / "tables"
    (run / "config").mkdir(parents=True)
    st.mkdir()
    tb.mkdir()
    (run / "config" / "config.json").write_text(
        json.dumps({"meta": {}, "config": {"run_id": "RUN_X", **(config_extra or {})}}), encoding="utf-8")
    np.savez(st / "spec_psffit_controls.npz", control_spectra=_controles(33, 1))
    np.savez(st / "spec_aperture_controls.npz", control_spectra=_controles(30, 2, ancho=3))
    if mascara is not None:
        np.save(st / "stage04b_bad_wavelength_mask.npy", mascara)
    wave = np.arange(6550.0, 6850.0, 1.25)
    cubo = np.random.default_rng(3).normal(size=(wave.size, 64, 64)).astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(wave, name="WAVELENGTH"),
                  fits.ImageHDU(cubo, name="CUBES")]).writeto(st / "stage02_xcorr_cube_stack.fits")
    campos = ["method", "position_label", "variant", "snr", "psf_fwhm_scale", "throughput", "recovered_snr"]
    filas = [[m, p, "nominal", "5.0", "1.0", "0.9", "4.5"]
             for m in ("aperture", "psffit") for p in ("real", "control1", "control2", "control3")]
    (tb / "injection_throughput_by_method.csv").write_text(
        "\n".join([",".join(campos)] + [",".join(f) for f in filas]) + "\n", encoding="utf-8")
    return run


class MetodoDeLosControlesTests(unittest.TestCase):
    def test_sin_clave_psffit_como_siempre(self):
        self.assertEqual(G1.controls_method({}), ("psffit", "default_psffit"))
        self.assertEqual(G1.controls_method(None), ("psffit", "default_psffit"))

    def test_el_canonico_de_D2(self):
        self.assertEqual(G1.controls_method({"x11_canonical_method": "aperture"}),
                         ("aperture", "config.x11_canonical_method"))

    def test_canonical_method_si_falta_la_de_D2(self):
        self.assertEqual(G1.controls_method({"canonical_method": "aperture"}), ("aperture", "config.canonical_method"))

    def test_la_de_D2_manda_como_en_D2(self):
        self.assertEqual(G1.controls_method({"x11_canonical_method": "psffit", "canonical_method": "aperture"})[0],
                         "psffit")

    def test_un_metodo_sin_controles_es_un_error(self):
        with self.assertRaisesRegex(ValueError, "x11_canonical_method"):
            G1.controls_method({"x11_canonical_method": "psf_fitting"})

    def test_los_ficheros_son_los_de_D1(self):
        from musepipe.stages.stage_x10_compare import stage_x10_paths
        with tempfile.TemporaryDirectory() as tmp:
            paths = stage_x10_paths("RUN_X", tmp)
            for metodo, nombre in G1.CONTROLS_FILES.items():
                self.assertEqual(Path(paths[f"controls_{metodo}_npz"]).name, nombre, metodo)


class CovarianzaDeCadaMetodoTests(unittest.TestCase):
    def test_lee_los_controles_del_metodo_pedido(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = _run_falso(tmp) / "stages"
            for metodo, n, ctrl in (("psffit", 33, _controles(33, 1)), ("aperture", 30, _controles(30, 2, ancho=3))):
                with self.subTest(metodo=metodo):
                    cov, neff, _boot, n_ctrl = G1.channel_covariance(st, metodo)
                    self.assertEqual(n_ctrl, n)
                    esperada = spectral_covariance_blocks(ctrl, block_size=200, max_lag=15)
                    self.assertEqual(cov["corr_length_channels_median"], esperada["corr_length_channels_median"])

    def test_canales_correlacionados_bajan_n_eff(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = _run_falso(tmp) / "stages"
            _c, neff_psffit, _b, _n = G1.channel_covariance(st, "psffit")
            _c, neff_aperture, _b, _n = G1.channel_covariance(st, "aperture")
            self.assertLess(neff_aperture, neff_psffit)

    def test_la_mascara_de_04b_se_aplica_a_cualquier_metodo(self):
        mascara = np.zeros(N_CANALES, dtype=bool)
        mascara[50:90] = True
        with tempfile.TemporaryDirectory() as tmp:
            st = _run_falso(tmp, mascara=mascara) / "stages"
            cov, *_ = G1.channel_covariance(st, "aperture")
            payload = G1.covariance_npz_payload(cov)
            self.assertEqual(int(payload["block_bounds"][-1, 1]), N_CANALES - 40)


class G1EnteroTests(unittest.TestCase):
    """`build_g1` sobre un run de mentira: qué controles usa y qué declara el QC."""

    def _corre(self, config_extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = _run_falso(tmp.name, config_extra)
        qc = G1.build_g1("RUN_X", project_root=tmp.name)
        npz = dict(np.load(run / "stages" / "g1_channel_covariance.npz"))
        return run, qc, npz

    def _npz_de(self, run, metodo):
        cov, *_ = G1.channel_covariance(run / "stages", metodo)
        return G1.covariance_npz_payload(cov)

    def test_con_el_canonico_aperture_usa_sus_controles_y_lo_declara(self):
        run, qc, npz = self._corre({"x11_canonical_method": "aperture"})
        self.assertEqual(qc["covariance"]["controls_method"], "aperture")
        self.assertEqual(qc["covariance"]["controls_method_source"], "config.x11_canonical_method")
        self.assertEqual(qc["inputs"]["controls"], "stages/spec_aperture_controls.npz")
        esperado = self._npz_de(run, "aperture")
        self.assertEqual(sorted(npz), sorted(esperado))
        for k in esperado:
            np.testing.assert_array_equal(npz[k], esperado[k], err_msg=k)
        self.assertTrue(qc["open_issues"][0]["issue"].startswith("30 controls used"))

    def test_sin_la_clave_psffit_como_siempre(self):
        run, qc, npz = self._corre({})
        self.assertEqual(qc["covariance"]["controls_method"], "psffit")
        self.assertEqual(qc["covariance"]["controls_method_source"], "default_psffit")
        self.assertEqual(qc["inputs"]["controls"], "stages/spec_psffit_controls.npz")
        esperado = self._npz_de(run, "psffit")
        for k in esperado:
            np.testing.assert_array_equal(npz[k], esperado[k], err_msg=k)
        self.assertTrue(qc["open_issues"][0]["issue"].startswith("33 controls used"))


if __name__ == "__main__":
    unittest.main()
