"""E2 T5 (spec E2 v3): los placebos se calibran en los CONTROLES, en ventanas sin línea de una regla escrita.

Antes T5 miraba el OBJETO en cuatro centros fijos con la FAP empírica, cuyo suelo con 33 controles (1/34 = 0.029)
está por encima del criterio de 0.01: no podía fallar nunca. Y el primer centro, 6200 Å, cae sobre las cabezas de
TiO de una enana M (auditoría del 2026-11-18). Ahora, por ventana y método, cada control contra la Gumbel de los
otros; la fracción bajo el criterio contra el 1 % esperado (binomial). El objeto queda como diagnóstico.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.extraction.product import FORMAT_VERSION, SpectrumProduct
from musepipe.io import CALIBRATED_CONTROLS_STAMP
from musepipe.placebo_windows import exclusion_reason, placebo_centers_A
from musepipe.stages.stage_h01_detect import gaussian_flux_template
from musepipe.stages.stage_h02_artifacts import (
    _compute_t5_placebos,
    stage_h02_paths,
    t5_controls_calibration,
)
from musepipe.stages.stage_x10_compare import METHOD_ORDER


def nulas_gaussianas(n_ventanas=10, n_controles=33, seed=0, contaminados=0, z_contaminado=6.0):
    """Máximos de 60 normales por control y ventana (una nula de máximos de verdad); `contaminados` controles
    por ventana llevan un rasgo de z fijo, como una cola que la Gumbel no describe."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_ventanas):
        z = rng.normal(0.0, 1.0, (n_controles, 60)).max(axis=1)
        z[:contaminados] = z_contaminado
        out[6100.0 + 25.0 * k] = z
    return out


class T5ControlesTests(unittest.TestCase):
    def test_a_calibrated_null_passes(self):
        r = t5_controls_calibration({"psffit": nulas_gaussianas()}, fap_estimator="parametric")
        self.assertEqual(r["status"], "pass")
        m = r["by_method"]["psffit"]
        self.assertEqual(m["n_trials"], 330)
        self.assertLess(m["fraction_below"], 0.03)

    def test_a_heavy_tail_fails(self):
        r = t5_controls_calibration({"psffit": nulas_gaussianas(contaminados=2)}, fap_estimator="parametric")
        self.assertEqual(r["status"], "fail")
        self.assertEqual(r["failing_methods"], ["psffit"])
        self.assertLess(r["by_method"]["psffit"]["binomial_p"], 0.01)

    def test_the_empirical_estimator_cannot_test_and_says_so(self):
        r = t5_controls_calibration({"psffit": nulas_gaussianas(contaminados=2)}, fap_estimator="empirical")
        self.assertEqual(r["status"], "unavailable")
        self.assertEqual(r["reason"], "empirical_estimator_floor_above_detection_fap")


class ReglaDeVentanasTests(unittest.TestCase):
    def test_the_rule_gives_the_windows_of_spec_v4(self):
        # spec E2 v4: con las bandas moleculares verificadas quedan dos (la v3, con la lista de memoria, daba diez)
        self.assertEqual(placebo_centers_A(), [6100.0, 6125.0])
        self.assertEqual(len(placebo_centers_A(molecular=False)), 22)

    def test_why_the_old_centers_go(self):
        self.assertTrue(exclusion_reason(6200.0).startswith("molecular:TiO"))
        self.assertTrue(exclusion_reason(6400.0).startswith("molecular:CaH"))
        self.assertTrue(exclusion_reason(6700.0).startswith("line:"))
        self.assertTrue(exclusion_reason(7100.0).startswith("molecular:TiO"))
        self.assertTrue(exclusion_reason(7575.0).startswith("telluric:O₂ A"))


def producto(method, wave, flux):
    return SpectrumProduct(
        wave_A=wave, flux=flux,
        flux_err=np.full(wave.size, 0.5), flux_err_emp=np.full(wave.size, 0.5),
        apcorr=np.ones(wave.size), npix_eff=np.full(wave.size, 9.0),
        flags=np.zeros(wave.size, dtype=np.int32),
        header={"FORMATV": FORMAT_VERSION, "METHOD": "optimal" if method.startswith("optimal") else method,
                "RUNID": "synthetic_t5", "SRCPOS_Y": 12.0, "SRCPOS_X": 16.0, "APERTURE": method,
                "WFRAME": "barycentric", "INCUBE": "cube.fits", "INCUBESH": "samecube", "NORMRAD": 25.0,
                "ERRMODE": "total", "APCMODE": "psf_model_norm_radius"},
        extra_columns={"cont_runmed": np.zeros(wave.size), "flux_err_total": np.full(wave.size, 0.5),
                       "flux_err_stat": np.full(wave.size, 0.5)},
    )


class T5ObjetoNoBloqueaTests(unittest.TestCase):
    def test_a_feature_in_the_object_is_a_diagnostic_not_a_failure(self):
        wave = np.arange(6040.0, 6200.0, 1.25)  # cubre las dos ventanas de la regla (6100 y 6125, spec E2 v4)
        flux = 40.0 * gaussian_flux_template(wave, 6100.0, 2.5)  # un rasgo fuerte en una ventana permitida
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            paths = stage_h02_paths("synthetic_t5", project_root=Path(tmp))
            paths["paths"].ensure_base_dirs()
            for method in METHOD_ORDER:
                producto(method, wave, flux).write(paths[f"spec_calibrated_{method}_object"])
                np.savez(paths[f"controls_calibrated_{method}_npz"],
                         control_spectra=rng.normal(0.0, 0.5, (33, wave.size)),
                         written_by=CALIBRATED_CONTROLS_STAMP)
            paths["stage00q_qc_json"].write_text(json.dumps({"m2_lsf": {"status": "green",
                                                                        "fwhm_at_halpha_A": 2.5}}))
            cfg = {"run_id": "synthetic_t5", "project_root": tmp, "h01_rv_sys_kms": 0.0,
                   "h01_expected_controls": 33, "h01_fap_estimator": "parametric"}
            t5 = _compute_t5_placebos(paths, cfg)
        self.assertEqual(t5["centers_source"], "rule (musepipe/placebo_windows.py)")
        self.assertEqual(t5["status"], "pass")
        self.assertTrue(t5["any_above_threshold"])
        self.assertEqual(t5["object_diagnostic_status"], "fail")
        en_6100 = [r for r in t5["rows"] if r.get("center_A") == 6100.0 and r["status"] == "ran"]
        self.assertEqual(len(en_6100), len(METHOD_ORDER))
        self.assertEqual(t5["controls"]["by_method"]["psffit"]["n_trials"], 66)


if __name__ == "__main__":
    unittest.main()
