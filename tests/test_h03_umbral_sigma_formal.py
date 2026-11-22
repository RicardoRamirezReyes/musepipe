"""El umbral de detección de E3 es z_umbral · σ formal, no z_umbral · max(formal, controles) (spec E3 v3, §2.1).

E1 barre los controles con el vector de error del OBJETO, así que los máximos de la cola (z_umbral, z_5σ) están en
unidades de la σ formal y ya llevan el exceso de dispersión de los controles. Desde el #160 la σ del límite es
max(formal, controles); multiplicar el umbral por ella contaba ese exceso dos veces (×1.38 en el psffit de ROXs 12 b,
lectura de la re-corrida del 2026-11-22). El límite `measured_plus_margin` (z_CL gaussiano) sigue con el máximo.
"""

import tempfile
import unittest

from musepipe.stages.stage_h03_limits import (
    _row_from_limits,
    limit_conversion_chain,
    matched_sigma_for_method_factor,
    threshold_sigma_from_payload,
)
from tests.test_h03_sigma_max_controles import H01_QC, run_sintetico

BASE = dict(z_threshold=3.0, z_5sigma_extrap=5.0, matched_sigma=2.0, throughput=1.0,
            throughput_err=0.0, distance_pc=100.0, distance_err_pc=0.0, av=0.0, av_err=0.0,
            a_halpha_over_av=1.0, lacc_lha_slope=1.0, lacc_lha_intercept=0.0,
            relation_scatter_dex=0.3, mass_msun=1.0, radius_rsun=1.0)

TAIL = {"tail_model": "gumbel", "n_controls": 33, "minimum_resolvable_fap": 1 / 34, "q99_resolvable": False,
        "z_99_empirical": 3.2, "z_99_gumbel": 3.0, "z_5sigma_extrap": 5.0, "tail_extrapolated_5sigma": True}
THROUGHPUT = {"throughput": 0.8, "throughput_err": 0.0, "snr_for_throughput": 3.0, "throughput_source": "test"}
PHYSICAL = {"distance_pc": 100.0, "distance_err_pc": 0.0, "av": 0.0, "av_err": 0.0, "a_halpha_over_av": 1.0,
            "lacc_lha_a": 1.0, "lacc_lha_b": 0.0, "relation_scatter_dex": 0.3, "companion_mass_msun": 0.01,
            "companion_radius_rsun": 0.2}


class CadenaConSigmaDelUmbralTests(unittest.TestCase):
    def test_el_umbral_y_el_5sigma_van_con_la_sigma_del_umbral(self):
        r = limit_conversion_chain(threshold_sigma=1.0, **BASE)
        self.assertAlmostEqual(r["f_stat_threshold_99"], 3.0)
        self.assertAlmostEqual(r["f_stat_99"], 3.0)
        self.assertAlmostEqual(r["f_stat_5sigma_extrap"], 5.0)
        self.assertAlmostEqual(r["threshold_sigma"], 1.0)

    def test_el_limite_medido_sigue_con_la_sigma_del_limite(self):
        r = limit_conversion_chain(threshold_sigma=1.0, measured_flux=2.0, z_cl=2.326, **BASE)
        self.assertAlmostEqual(r["f_stat_99"], 2.0 + 2.326 * 2.0)
        self.assertAlmostEqual(r["f_stat_threshold_99"], 3.0)
        self.assertAlmostEqual(r["z_limit"], (2.0 + 2.326 * 2.0) / 2.0)

    def test_sin_sigma_del_umbral_es_la_del_limite(self):
        r = limit_conversion_chain(**BASE)
        self.assertAlmostEqual(r["f_stat_threshold_99"], 6.0)
        self.assertAlmostEqual(r["threshold_sigma"], 2.0)


class SigmaDelUmbralDelPayloadTests(unittest.TestCase):
    def test_con_la_formal_guardada_usa_la_formal(self):
        self.assertEqual(threshold_sigma_from_payload({"matched_sigma": 2.0, "sigma_formal": 1.5}), 1.5)

    def test_sin_formal_usa_la_del_limite(self):
        self.assertEqual(threshold_sigma_from_payload({"matched_sigma": 2.0}), 2.0)
        self.assertEqual(threshold_sigma_from_payload({"matched_sigma": 2.0, "sigma_formal": ""}), 2.0)


class FilaConControlesRuidososTests(unittest.TestCase):
    """Un run sintético con controles más ruidosos que el error formal: la σ del límite es la de los controles."""

    def _payload(self, root):
        paths = run_sintetico(root, ruido_controles=1.5)
        payload = matched_sigma_for_method_factor(paths, {}, H01_QC, [], "psffit", 1.0)
        self.assertGreater(payload["sigma_controls"], 2.0 * payload["sigma_formal"])
        self.assertEqual(payload["matched_sigma"], payload["sigma_controls"])
        return payload

    def _fila(self, payload, limit_payload):
        return _row_from_limits(method="psffit", canonical_method="psffit", factor=1.0, tail=TAIL,
                                sigma_payload=payload, throughput_payload=THROUGHPUT, physical=PHYSICAL,
                                tail_estimator="parametric", limit_payload=limit_payload)

    def test_el_umbral_es_z_por_la_formal(self):
        with tempfile.TemporaryDirectory() as root:
            payload = self._payload(root)
            fila = self._fila(payload, {"limit_definition": "detection_threshold"})
            self.assertAlmostEqual(fila["f_stat_threshold_99"] / payload["sigma_formal"], 3.0)
            self.assertAlmostEqual(fila["f_stat_99"], fila["f_stat_threshold_99"])
            self.assertAlmostEqual(fila["f_stat_5sigma_extrap"] / payload["sigma_formal"], 5.0)
            self.assertAlmostEqual(fila["threshold_sigma"], payload["sigma_formal"])
            self.assertAlmostEqual(fila["matched_sigma"], payload["sigma_controls"])

    def test_el_limite_medido_usa_el_maximo(self):
        with tempfile.TemporaryDirectory() as root:
            payload = self._payload(root)
            fila = self._fila(payload, {"limit_definition": "measured_plus_margin", "z_cl": 2.326,
                                        "f_measured": 0.1, "z_measured": 0.0, "f_measured_source": "test"})
            self.assertAlmostEqual(fila["f_stat_99"], 0.1 + 2.326 * payload["sigma_controls"])
            self.assertAlmostEqual(fila["f_stat_threshold_99"] / payload["sigma_formal"], 3.0)


if __name__ == "__main__":
    unittest.main()
