"""La σ del límite de E3 es la mayor entre la formal y la dispersión de los controles (spec E3 v3).

El paper decía «σ is the dispersion of the same statistic at the control positions» y E3 usaba la σ formal del
vector de error. Medido el 2026-11-18: la dispersión de los controles es 0.66-1.39 veces la formal según el
método. Decisión del autor del 2026-11-20: la mayor de las dos. Aquí un run sintético con controles más ruidosos
y más tranquilos que el error del objeto, y sin controles.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.io import CALIBRATED_CONTROLS_STAMP
from musepipe.stages.stage_h03_limits import (
    SIGMA_RULE,
    _matched_sigma_from_product,
    matched_sigma_for_method_factor,
    stage_h03_paths,
)
from tests.test_h01_helpers import h01_product

H01_QC = {"line": {"rest_A": 6562.8, "rv_sys_kms": 0.0}, "templates": {"lsf_fwhm_A": 2.5}}


def run_sintetico(root, ruido_controles=None, n=40):
    stage = Path(root) / "runs" / "RUN_X" / "stages"
    stage.mkdir(parents=True)
    p = h01_product()
    p.extra_columns["flux_err_stat"] = np.full(p.wave_A.size, 0.5)
    p.write(stage / "spec_calibrated_psffit_object.fits")
    if ruido_controles is not None:
        rng = np.random.default_rng(3)
        ctr = rng.normal(0.0, float(ruido_controles), size=(n, p.wave_A.size))
        np.savez(stage / "spec_calibrated_psffit_controls.npz", control_spectra=ctr,
                 written_by=CALIBRATED_CONTROLS_STAMP)
    return stage_h03_paths("RUN_X", root)


class H03SigmaMaxControlesTests(unittest.TestCase):
    def test_noisier_controls_set_the_sigma(self):
        with tempfile.TemporaryDirectory() as root:
            paths = run_sintetico(root, ruido_controles=1.5)
            formal = _matched_sigma_from_product(paths, H01_QC, "psffit", 1.0)["matched_sigma"]
            out = matched_sigma_for_method_factor(paths, {}, H01_QC, [], "psffit", 1.0)
            self.assertEqual(out["sigma_rule"], SIGMA_RULE)
            self.assertAlmostEqual(out["sigma_formal"], formal)
            self.assertEqual(out["n_controls_sigma"], 40)
            self.assertGreater(out["sigma_controls"], 2.0 * formal)
            self.assertEqual(out["matched_sigma"], out["sigma_controls"])
            self.assertTrue(out["sigma_source"].startswith("controls"))
            self.assertNotIn("sigma_issue", out)

    def test_quieter_controls_keep_the_formal_sigma(self):
        with tempfile.TemporaryDirectory() as root:
            paths = run_sintetico(root, ruido_controles=0.1)
            out = matched_sigma_for_method_factor(paths, {}, H01_QC, [], "psffit", 1.0)
            self.assertLess(out["sigma_controls"], out["sigma_formal"])
            self.assertEqual(out["matched_sigma"], out["sigma_formal"])
            self.assertEqual(out["sigma_source"], "recomputed_h01_estimator")

    def test_without_controls_it_says_so(self):
        with tempfile.TemporaryDirectory() as root:
            paths = run_sintetico(root, ruido_controles=None)
            out = matched_sigma_for_method_factor(paths, {}, H01_QC, [], "psffit", 1.0)
            self.assertIsNone(out["sigma_controls"])
            self.assertEqual(out["matched_sigma"], out["sigma_formal"])
            self.assertIn("formal one only", out["sigma_issue"])

    def test_the_config_knob_still_wins(self):
        with tempfile.TemporaryDirectory() as root:
            paths = run_sintetico(root, ruido_controles=1.5)
            cfg = {"h03_matched_sigma_by_method": {"psffit": {"1.0": 7.0}}}
            out = matched_sigma_for_method_factor(paths, cfg, H01_QC, [], "psffit", 1.0)
            self.assertEqual(out["matched_sigma"], 7.0)


if __name__ == "__main__":
    unittest.main()
