"""D1 acepta Aperture extraido por exposicion (cambio 13 de la re-corrida final, 2026-12-21).

C2 por exposicion (`x01_extraction = per_exposure`, cambio 1) mide el compañero en cada exposicion y combina las
medidas: su `INCUBESH` es el sha del plan de exposiciones, no el de un cubo. D1 exigia el MISMO `INCUBESH` que
Aperture a los otros cinco y paraba. Ahora:

- un producto que declara `EXTRMODE = per_exposure` queda fuera de la comparacion de cubos, y D1 lo declara (en sus
  avisos y en la clave `per_exposure_inputs` del QC);
- los productos del cubo combinado se siguen exigiendo de UN solo cubo entre ellos (con la excepcion de C1b de
  siempre), con referencia en el primero de ellos;
- malla de lambda, RUNID, WFRAME, NORMRAD y SCALEREF se siguen exigiendo iguales para todos;
- sin productos por exposicion, todo es lo de antes, mensajes incluidos.
"""
import tempfile
import unittest
from unittest import mock

import numpy as np

from musepipe.stages import stage_x10_compare as X10
from musepipe.stages.stage_x02_optimal import PEROBS_CUBE_SOURCE
from musepipe.stages.stage_x10_compare import (PER_EXPOSURE_EXTRACTION, is_per_exposure, per_exposure_inputs,
                                               validate_product_set)
from tests.test_compare_verdicts import make_product, make_products, make_wave


def _por_exposicion(products, name="aperture", plan="sha_del_plan", nexp=26, comb="perexp_filter_band"):
    """El producto `name` pasa a ser por exposicion: otro INCUBESH (el del plan) y su cabecera de C2."""
    h = products[name].header
    h["INCUBE"] = "stages/stream_combine_plan.json"
    h["INCUBESH"] = plan
    h["EXTRMODE"] = PER_EXPOSURE_EXTRACTION
    h["NEXP"] = nexp
    h["COMBMODE"] = comb
    h["RESPDIV"] = "blurred_primary"
    return products


class SinProductosPorExposicionTests(unittest.TestCase):
    """Lo de antes, al bit."""

    def test_el_conjunto_de_siempre_pasa_y_no_declara_nada(self):
        products = make_products()
        avisos = validate_product_set(products)
        self.assertTrue(all("BKGMODE" in a for a in avisos))
        self.assertEqual(per_exposure_inputs(products), {})

    def test_aperture_de_otro_cubo_sin_declararlo_sigue_parando_con_el_mensaje_de_siempre(self):
        products = make_products()
        products["aperture"].header["INCUBESH"] = "otro_cubo"
        with self.assertRaisesRegex(ValueError, "optimal_ls INCUBESH differs from aperture"):
            validate_product_set(products)

    def test_otro_valor_de_EXTRMODE_no_cuenta_como_por_exposicion(self):
        products = make_products()
        products["aperture"].header["EXTRMODE"] = "cube"
        products["aperture"].header["INCUBESH"] = "otro_cubo"
        self.assertFalse(is_per_exposure(products["aperture"]))
        with self.assertRaisesRegex(ValueError, "INCUBESH"):
            validate_product_set(products)

    def test_el_psfsub_de_C1b_sigue_comparado_contra_aperture(self):
        products = make_products()
        products["optimal_psfsub"].header["INCUBESH"] = "cubo_de_C1b"
        products["optimal_psfsub"].header["CUBESRC"] = PEROBS_CUBE_SOURCE
        avisos = validate_product_set(products)
        self.assertTrue(any("derived cube" in a and "differs from aperture;" in a for a in avisos), avisos)


class AperturePorExposicionTests(unittest.TestCase):
    def test_pasa_y_lo_declara(self):
        products = _por_exposicion(make_products())
        avisos = validate_product_set(products)
        dicho = [a for a in avisos if "per exposure" in a]
        self.assertEqual(len(dicho), 1, avisos)
        self.assertIn("aperture", dicho[0])
        self.assertIn("NEXP=26", dicho[0])
        self.assertIn("checked against optimal_ls", dicho[0])

    def test_lo_que_declara_el_QC(self):
        products = _por_exposicion(make_products())
        self.assertEqual(per_exposure_inputs(products), {"aperture": {
            "extraction_mode": "per_exposure",
            "incube": "stages/stream_combine_plan.json",
            "incubesh": "sha_del_plan",
            "n_exposures": 26,
            "combination": "perexp_filter_band",
            "response_division": "blurred_primary",
        }})

    def test_con_el_psfsub_de_C1b_la_referencia_del_cubo_es_optimal_ls(self):
        products = _por_exposicion(make_products())
        products["optimal_psfsub"].header["INCUBESH"] = "cubo_de_C1b"
        products["optimal_psfsub"].header["CUBESRC"] = PEROBS_CUBE_SOURCE
        avisos = validate_product_set(products)
        self.assertTrue(any("derived cube" in a and "differs from optimal_ls;" in a for a in avisos), avisos)

    def test_dos_cubos_combinados_distintos_siguen_parando(self):
        products = _por_exposicion(make_products())
        products["psffit"].header["INCUBESH"] = "otro_cubo"
        with self.assertRaisesRegex(ValueError, "psffit INCUBESH differs from optimal_ls"):
            validate_product_set(products)

    def test_la_malla_de_lambda_se_sigue_exigiendo(self):
        products = make_products()
        wave = make_wave().copy()
        wave[10] += 0.25
        products["aperture"] = make_product("aperture", np.full(wave.size, 100.0), wave=wave)
        _por_exposicion(products)
        with self.assertRaisesRegex(ValueError, "wavelength grid"):
            validate_product_set(products)

    def test_NORMRAD_RUNID_y_WFRAME_se_siguen_exigiendo(self):
        for clave, valor, mensaje in (("NORMRAD", 30.0, "NORMRAD"), ("RUNID", "otro_run", "RUNID"),
                                      ("WFRAME", "barycentric", "WFRAME")):
            with self.subTest(clave=clave):
                products = _por_exposicion(make_products())
                products["psffit"].header[clave] = valor
                with self.assertRaisesRegex(ValueError, mensaje):
                    validate_product_set(products)

    def test_SCALEREF_se_sigue_exigiendo(self):
        products = _por_exposicion(make_products())
        for name in products:
            products[name].header["BKGMODE"] = "x"
            products[name].header["SCALEREF"] = "empirical_total_flux"
        products["aperture"].header["SCALEREF"] = "normrad_total_flux"
        with self.assertRaisesRegex(ValueError, "SCALEREF"):
            validate_product_set(products)

    def test_dos_productos_por_exposicion_de_planes_distintos_paran(self):
        products = _por_exposicion(make_products())
        _por_exposicion(products, name="sgf", plan="otro_plan")
        with self.assertRaisesRegex(ValueError, "different exposure plans"):
            validate_product_set(products)

    def test_dos_productos_por_exposicion_del_mismo_plan_pasan(self):
        products = _por_exposicion(make_products())
        _por_exposicion(products, name="sgf")
        avisos = validate_product_set(products)
        self.assertEqual(sum("per exposure" in a for a in avisos), 2)
        self.assertEqual(sorted(per_exposure_inputs(products)), ["aperture", "sgf"])


class ElQCLoDeclaraTests(unittest.TestCase):
    """`compute_stage_x10_products` pone `per_exposure_inputs` en el QC solo si hay productos por exposicion."""

    def _qc(self, products):
        with tempfile.TemporaryDirectory() as tmp:
            paths = X10.stage_x10_paths("RUN_X", tmp)
            with mock.patch.object(X10, "load_method_products", return_value=products), \
                 mock.patch.object(X10, "load_control_spectra", return_value={}), \
                 mock.patch.object(X10, "load_g1_inputs", return_value={}), \
                 mock.patch.object(X10, "compare_methods", return_value=([], [], {"verdict": "x"})):
                return X10.compute_stage_x10_products({"run_id": "RUN_X", "project_root": tmp}, paths).qc

    def test_con_aperture_por_exposicion(self):
        qc = self._qc(_por_exposicion(make_products()))
        self.assertEqual(qc["per_exposure_inputs"]["aperture"]["n_exposures"], 26)

    def test_sin_el_la_clave_no_aparece(self):
        self.assertNotIn("per_exposure_inputs", self._qc(make_products()))


if __name__ == "__main__":
    unittest.main()
