"""El flujo de una línea: un estimador único (decisión del autor del 2026-11-20, auditoría del 2026-11-18, T1).

- G2 mide el error del ajuste gaussiano de anchura libre (x) LSF en los controles (`flux_fit_sigma_emp`);
- G3 toma ese ajuste como flujo de una detección (antes, la integración directa), y lo dice;
- E1 publica también el máximo del barrido a 1x LSF, para comparar los métodos a un mismo ancho (`matched_flux`
  es el de la plantilla de z máxima, y mezclar anchos inventaba el 12.1 % de dispersión entre métodos).
"""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.constants import fwhm_to_sigma
from musepipe.lines import build_windows, measure_catalog
from musepipe.stages.stage_g3_accretion import compute_stage_g3_accretion, stage_g3_paths
from musepipe.stages.stage_h01_detect import analyze_halpha_method, matched_filter_scan
from tests.test_g3_accretion_multiline import _cfg
from tests.test_h01_helpers import h01_controls, h01_product

LINEA = {"name": "Halpha", "wave_A": 6562.8}


def gauss(wave, center, flux, sigma):
    return flux / (sigma * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((wave - center) / sigma) ** 2)


class G2SigmaDelAjusteTests(unittest.TestCase):
    def test_the_fit_error_is_measured_on_the_controls(self):
        wave = np.linspace(6400.0, 6720.0, 320)
        lsf = 2.5
        sig_tot = np.hypot(fwhm_to_sigma(lsf), 1.2)
        rng = np.random.default_rng(5)
        flux = 100.0 + gauss(wave, 6562.8, 400.0, sig_tot) + rng.normal(0.0, 1.0, wave.size)
        ruido = 3.0  # los controles dispersan 3 veces lo que dice el error
        controles = rng.normal(0.0, ruido, (200, wave.size)) + 100.0
        m = measure_catalog(wave, flux, np.ones(wave.size), [LINEA], lsf_fwhm_A=lsf, n_mc=0,
                            control_fluxes=controles)[0]
        self.assertAlmostEqual(m.flux_fit, 400.0, delta=15.0)
        # σ esperada de la amplitud de una gaussiana fija con ruido blanco de 3 por canal
        prof = np.exp(-0.5 * ((wave - m.centroid_A) / sig_tot) ** 2)
        line_mask = build_windows(wave, LINEA)[0]
        sigma_amp = ruido / np.sqrt(np.sum(prof[line_mask] ** 2))
        esperada = sigma_amp * sig_tot * np.sqrt(2.0 * np.pi)
        self.assertAlmostEqual(m.flux_fit_sigma_emp / esperada, 1.0, delta=0.15)
        self.assertGreater(m.flux_fit_sigma_emp, 2.0 * m.flux_fit_err)  # no es el error de la amplitud

    def test_without_controls_there_is_no_empirical_sigma(self):
        wave = np.linspace(6400.0, 6720.0, 320)
        flux = 100.0 + gauss(wave, 6562.8, 400.0, 1.5)
        m = measure_catalog(wave, flux, np.ones(wave.size), [LINEA], lsf_fwhm_A=2.5, n_mc=0)[0]
        self.assertTrue(np.isnan(m.flux_fit_sigma_emp))


class G3FlujoDelAjusteTests(unittest.TestCase):
    def _run(self, tmp, columnas, valores):
        rundir = Path(tmp) / "runs" / "syn"
        (rundir / "tables").mkdir(parents=True)
        (rundir / "stages").mkdir(parents=True)
        with (rundir / "tables" / "g2_line_measurements.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "rest_A", "status", "flux_upper_limit_5sigma", "flux_direct", *columnas])
            w.writerow(["Halpha", "6562.80", "detected", "", "6.0e3", *valores])
        return stage_g3_paths("syn", project_root=Path(tmp))

    def test_a_detection_uses_the_gaussian_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _rows, qc = compute_stage_g3_accretion(_cfg(), self._run(tmp, ["flux_fit"], ["5.0e3"]))
            self.assertTrue(qc["halpha_flux_source"].startswith("G2 Gaussian fit"))

    def test_without_a_fit_it_falls_back_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            _rows, qc = compute_stage_g3_accretion(_cfg(), self._run(tmp, ["flux_fit"], ["nan"]))
            self.assertEqual(qc["halpha_flux_source"], "G2 direct integration (no profile fit)")


class E1UnAnchoTests(unittest.TestCase):
    def test_the_1x_columns_are_the_scan_maximum_at_1x(self):
        lsf = 2.5
        p = h01_product(signal_flux=30.0, lsf_fwhm_A=2.0 * lsf)  # una línea más ancha que la LSF
        r = analyze_halpha_method("psffit", p, h01_controls(n_controls=40, noise=0.5),
                                  rv_sys_kms=0.0, lsf_fwhm_A=lsf, width_factors=(1.0, 2.0, 4.0))
        self.assertEqual(r.row["template_factor"], 2.0)  # el máximo global elige 2x
        uno = matched_filter_scan(p.wave_A, p.flux, p.flux_err, r.object_scan["centers_A"], lsf, (1.0,))
        j = int(np.nanargmax(uno["z"][0]))
        self.assertAlmostEqual(r.row["flux_lsf1"], float(uno["flux"][0][j]))
        self.assertAlmostEqual(r.row["z_lsf1"], float(uno["z"][0][j]))
        self.assertLess(r.row["flux_lsf1"], r.row["matched_flux"])  # 1x pierde flujo en una línea ancha


if __name__ == "__main__":
    unittest.main()
