"""El término de PSF ±10 % del error del throughput, por método, y sin contar dos veces (auditoría 2026-11-18, 9).

E4 juntaba el efecto de las variantes de PSF de los seis métodos en una mediana (para 12 b, ±0.09 en todos,
cuando el de psffit es ±0.07) y devolvía 0.0 en silencio sin variantes; E3 además metía esas filas de variantes en
la mediana y en la dispersión del throughput nominal, y luego les sumaba el mismo término.
"""

import unittest

import numpy as np

from musepipe.stages.stage_h03_limits import _psf_perturbation_frac, _throughput_records, interpolate_throughput
from musepipe.stages.stage_h04_injection import _psf_perturbation_pct, _psf_perturbation_pct_by_method


def fila(method, variant, throughput, snr=5.0):
    return {"method": method, "variant": variant, "position_label": "real", "continuum_mode": "none",
            "template_factor": 1.0, "input_snr": snr, "snr": snr, "throughput": throughput, "throughput_err": 0.0}


FILAS = [
    fila("a", "nominal", 1.0), fila("a", "psf_minus10", 0.9), fila("a", "psf_plus10", 1.1),
    fila("b", "nominal", 1.0), fila("b", "psf_minus10", 0.95), fila("b", "psf_plus10", 1.05),
    fila("c", "nominal", 1.0),
]


class E4PsfPorMetodoTests(unittest.TestCase):
    def test_each_method_gets_its_own_term(self):
        out = _psf_perturbation_pct_by_method(FILAS, ["a", "b", "c"])
        self.assertAlmostEqual(out["a"], 10.0)
        self.assertAlmostEqual(out["b"], 5.0)
        self.assertIsNone(out["c"])  # sin variantes: no medido, no 0.0

    def test_the_pooled_scalar_is_as_before(self):
        self.assertAlmostEqual(_psf_perturbation_pct(FILAS, ["a", "b"]), 7.5)
        self.assertEqual(_psf_perturbation_pct(FILAS, ["c"]), 0.0)


class E3PsfPorMetodoTests(unittest.TestCase):
    QC = {"throughput": {"psf_perturbation_pct": 7.5,
                         "psf_perturbation_pct_by_method": {"a": 10.0, "b": 5.0, "c": None}}}

    def test_e3_reads_the_term_of_its_method(self):
        self.assertEqual(_psf_perturbation_frac(self.QC, "a"), (0.10, "per_method"))
        self.assertEqual(_psf_perturbation_frac(self.QC, "c"), (None, "unmeasured_for_method"))
        self.assertEqual(_psf_perturbation_frac({"throughput": {"psf_perturbation_pct": 7.5}}, "a"),
                         (0.075, "pooled_all_methods"))

    def test_psf_variant_rows_do_not_enter_the_nominal_throughput(self):
        recs = _throughput_records(FILAS, h04_qc=self.QC, method="a")
        self.assertEqual(len(recs), 1)
        self.assertAlmostEqual(recs[0]["throughput"], 1.0)
        self.assertAlmostEqual(recs[0]["throughput_err"], 0.10)

    def test_the_payload_says_where_the_psf_term_comes_from(self):
        filas = FILAS + [dict(fila("a", "nominal", 1.0, snr=3.0)), dict(fila("c", "nominal", 1.0, snr=3.0))]
        out = interpolate_throughput(filas, "a", 1.0, 4.0, h04_qc=self.QC)
        self.assertEqual(out["psf_term"], "per_method")
        self.assertTrue(np.isclose(out["throughput_err"], 0.10))
        out = interpolate_throughput(filas, "c", 1.0, 4.0, h04_qc=self.QC)
        self.assertEqual(out["psf_term"], "unmeasured_for_method")


if __name__ == "__main__":
    unittest.main()
