"""Con R, el sesgo del fondo queda corregido y la fila de D2 lo dice (cambio 6 de la re-corrida final, 19-12).

Plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3 fila 6). El anillo de fondo se come
parte de las alas del compañero (término B, `x11_bkg_selfsub_frac`: −1.4 % en ROXs 12 b y −1.5 % en ROXs 42B b,
medidos sin R) y hasta hoy la fila de D2 decía «declarado, no aplicado». C2 por exposición con la respuesta (cambio 3)
mide R poniendo en los controles una fuente con la imagen y el brillo del compañero y midiéndola con la MISMA caja y el
MISMO anillo: lo que el anillo se come de las alas lo corrige R. El producto de C2 lo declara en su cabecera
(`RESPDIV`), y con ella la fila es `applied_via_response`; sin ella, la de siempre.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.stages.stage_x11_calibrate import (
    CalibrationCorrections,
    _error_budget_rows,
    calibrate_spectrum_product,
    compute_stage_x11_products,
    stage_x11_paths,
)
from tests.test_calibrate_no_double import calibration_product
from tests.test_x11_spectra_table import METHOD_KEYS, _product

DECLARADO = dict(bkg_selfsub_frac=-0.0142, bkg_selfsub_source="Termino B de scripts/m_elige_r_out.py")


def _fila(response_division=None, **kw):
    ceros = np.zeros(4)
    filas = _error_budget_rows(ceros, ceros, ceros, ceros, ceros, ceros, CalibrationCorrections(**kw),
                               response_division=response_division)
    return {r["term"]: r for r in filas}["background_selfsub"]


class RowTests(unittest.TestCase):
    def test_without_r_the_row_is_that_of_today(self):
        ceros = np.zeros(4)
        for kw in ({}, DECLARADO):
            hoy = {r["term"]: r for r in _error_budget_rows(ceros, ceros, ceros, ceros, ceros, ceros,
                                                           CalibrationCorrections(**kw))}["background_selfsub"]
            with self.subTest(declarado=bool(kw)):
                self.assertEqual(_fila(None, **kw), hoy)
                self.assertEqual(_fila("", **kw), hoy)
                self.assertEqual(hoy["type"], "bias_declared_not_applied")

    def test_with_r_the_row_says_it_is_corrected(self):
        fila = _fila("blurred_primary")
        self.assertEqual(fila["type"], "applied_via_response")
        self.assertIsNone(fila["value"])
        self.assertIn("RESPDIV=blurred_primary", fila["source"])
        self.assertIn("no se vuelve a medir", fila["note"])
        self.assertNotIn("declared_value_superseded", fila)

    def test_a_value_declared_without_r_is_kept_but_not_applied(self):
        fila = _fila("blurred_primary", **DECLARADO)
        self.assertEqual(fila["type"], "applied_via_response")
        self.assertIsNone(fila["value"])
        self.assertAlmostEqual(fila["declared_value_superseded"], -0.0142)
        self.assertIn("m_elige_r_out", fila["declared_source"])
        self.assertIn("no se aplica", fila["note"])


class CalibrateTests(unittest.TestCase):
    def _budget(self, product):
        cal = calibrate_spectrum_product(product, CalibrationCorrections(**DECLARADO), method="aperture",
                                         canonical=True)
        return {r["term"]: r for r in cal.error_budget}["background_selfsub"], cal

    def test_the_header_of_c2_decides(self):
        sin = calibration_product("aperture")
        self.assertEqual(self._budget(sin)[0]["type"], "bias_declared_not_applied")
        con = calibration_product("aperture")
        con.header["RESPDIV"] = "blurred_primary"
        fila, cal = self._budget(con)
        self.assertEqual(fila["type"], "applied_via_response")
        # la cabecera viaja al producto calibrado, y nada más cambia
        self.assertEqual(cal.product.header["RESPDIV"], "blurred_primary")
        a, b = self._budget(sin)[1].product, cal.product
        np.testing.assert_array_equal(a.flux, b.flux)
        np.testing.assert_array_equal(a.flux_err, b.flux_err)


class StageTests(unittest.TestCase):
    """D2 entero, leyendo los productos de disco: solo el método con `RESPDIV` cambia de fila."""

    def test_only_the_method_divided_by_r_changes_its_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = stage_x11_paths("syn", project_root=root)
            paths["paths"].ensure_base_dirs()
            paths["stage00q_qc_json"].write_text(json.dumps({
                "stage": "00q_cube_qc", "run_id": "syn",
                "cube": {"wavelength_frame": "barycentric", "vbary_kms": 4.0},
                "m1_wavelength": {"status": "green", "offset_median_A": 0.0},
                "m3_flux": {"status": "green", "scale_factor": 1.0}}), encoding="utf-8")
            for method, key in METHOD_KEYS.items():
                p = _product(method)
                if method == "aperture":
                    p.header["RESPDIV"] = "blurred_primary"
                p.write(paths[key])
            cfg = {"run_id": "syn", "project_root": str(root), "x11_canonical_method": "aperture",
                   "x11_bkg_selfsub_frac": -0.0142, "x11_bkg_selfsub_source": "termino B"}
            out = compute_stage_x11_products(cfg, paths)
            canonico = {r["term"]: r for r in out.qc["error_budget"]}["background_selfsub"]
            self.assertEqual(canonico["type"], "applied_via_response")
            self.assertAlmostEqual(canonico["declared_value_superseded"], -0.0142)
            for method in METHOD_KEYS:
                if method == "aperture":
                    continue
                fila = {r["term"]: r for r in out.calibrated[method].error_budget}["background_selfsub"]
                with self.subTest(method=method):
                    self.assertEqual(fila["type"], "bias_declared_not_applied")
                    self.assertAlmostEqual(fila["value"], -0.0142)


if __name__ == "__main__":
    unittest.main()
