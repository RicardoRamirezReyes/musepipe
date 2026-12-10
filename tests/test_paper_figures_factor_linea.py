"""El factor de la línea (`MUSE_FACTOR_LINEA`, la corrección de la noche mala de ROXs 12 b, autor 2026-12-02) en
`scripts/paper_figures.py`: el Mdot medido de la figura Mdot-masa se multiplica por factor^a, con la `a` de la
relación L_acc–L_Hα del run, y sus errores con él. Sin la variable, o con un factor declarado para otro run, la
figura da lo de G3, bit a bit; una cota no se multiplica (es de E3, no de la línea detectada).

Sintético: no lee runs/. Añadido con la fusión de las copias de sesión (2026-12-10), porque hasta entonces
`paper_figures.py` con la variable puesta daba el Mdot sin corregir y nada lo decía."""
import os
import unittest
from unittest import mock

from tests._datos import carga_script

RUN = "run_de_prueba"
A = 1.13
F = 1.04651
MDOT = 2.2e-13


class _Objeto:
    """Lo que `_mdot_de_este_trabajo` y `_factor_linea` leen de un objeto del paper, sin runs/."""

    def __init__(self, etiqueta="empirical_inference", veredicto="detection", run_id=RUN):
        self.nombre = "prueba"
        if run_id is not None:
            self.run_id = run_id
        self.config = {"h03_companion_mass_msun": 0.0167, "h03_lacc_lha_a": A}
        self._qc = {"stage_g3_qc.json": {"mdot_p50_msun_yr": MDOT, "mdot_label": etiqueta},
                    "stage_h01_qc.json": {"verdict": {"verdict": veredicto}},
                    "stage_x11_qc.json": {"canonical_method": "psffit"}}
        self._filas = {"g3_physical_properties.csv": [{"property": "mdot", "label": etiqueta,
                                                       "err_stat_lo": "1e-14", "err_stat_hi": "2e-14"}],
                       "halpha_upper_limits.csv": [{"row_kind": "method", "method": "psffit",
                                                    "mdot_msun_yr": "3.3e-14"}]}

    def qc(self, nombre):
        return self._qc[nombre]

    def filas(self, nombre):
        return self._filas[nombre]


class FactorEnLaFiguraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = carga_script("paper_figures")

    def _mdot(self, variable, **kw):
        with mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": variable}):
            return self.pf._mdot_de_este_trabajo(_Objeto(**kw))

    def test_sin_la_variable_es_lo_de_g3_bit_a_bit(self):
        r = self._mdot("")
        self.assertEqual((r["mdot"], r["lo"], r["hi"], r["limite"]), (MDOT, 1e-14, 2e-14, False))
        with mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": ""}):
            self.assertEqual(self.pf._factor_linea(_Objeto()), (1.0, 1.0))

    def test_con_el_factor_de_su_run_escala_con_a(self):
        r = self._mdot(f"{RUN}:{F}")
        k = F ** A
        self.assertAlmostEqual(r["mdot"] / MDOT, k, places=12)
        self.assertAlmostEqual(r["lo"] / 1e-14, k, places=12)
        self.assertAlmostEqual(r["hi"] / 2e-14, k, places=12)
        self.assertGreater(k, F)                      # a > 1: el Mdot sube más que el flujo

    def test_el_factor_de_otro_run_no_cambia_nada(self):
        r = self._mdot(f"otro_run:{F}")
        self.assertEqual((r["mdot"], r["lo"], r["hi"]), (MDOT, 1e-14, 2e-14))

    def test_un_objeto_sin_run_no_lleva_factor(self):
        r = self._mdot(f"{RUN}:{F}", run_id=None)
        self.assertEqual(r["mdot"], MDOT)

    def test_una_cota_no_se_multiplica(self):
        r = self._mdot(f"{RUN}:{F}", etiqueta="upper_limit", veredicto="non_detection")
        self.assertTrue(r["limite"])
        self.assertAlmostEqual(r["mdot"], 3.3e-14)


if __name__ == "__main__":
    unittest.main()
