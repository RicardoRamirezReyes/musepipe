"""El flujo de Hα de una detección en los scripts del paper es el que declara G3, no siempre `flux_direct`.

Desde el 2026-11-20 G3 calcula L_acc con el ajuste gaussiano de G2 (`flux_fit`); `paper_figures._entrada_extincion`
(la figura de la extinción, `pab_brg.py`, `disco_cotas.py`, `paper_cifras_extincion.py`) seguía leyendo la
integración directa como «la de G3» (lectura de la re-corrida del 2026-11-22, §5.3). Se lee del QC de G3, para que la
curva de Ṁ caiga sobre el número publicado con un G3 de antes y con uno de ahora. Sin datos reales.
"""
from __future__ import annotations

import unittest

from tests.test_paper_figures_g3 import _modulo

LINEA = {"name": "Halpha", "flux_direct": "2202.3", "flux_fit": "2130.1"}


class _Objeto:
    def __init__(self, fuente):
        self.nombre = "falso"
        self._g3 = {} if fuente is None else {"halpha_flux_source": fuente}

    def qc(self, nombre):
        assert nombre == "stage_g3_qc.json", nombre
        return self._g3


class FlujoHalphaDeG3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = _modulo()

    def test_el_g3_de_ahora_usa_el_ajuste(self):
        f, fuente = self.pf.flujo_halpha_de_g3(
            _Objeto("G2 Gaussian fit (free width convolved with the LSF)"), LINEA)
        self.assertAlmostEqual(f, 2130.1)
        self.assertIn("flux_fit", fuente)

    def test_un_g3_de_antes_usa_la_directa(self):
        f, fuente = self.pf.flujo_halpha_de_g3(_Objeto("G2 direct integration"), LINEA)
        self.assertAlmostEqual(f, 2202.3)
        self.assertIn("flux_direct", fuente)

    def test_sin_la_clave_sigue_la_regla_de_g3(self):
        f, _ = self.pf.flujo_halpha_de_g3(_Objeto(None), LINEA)
        self.assertAlmostEqual(f, 2130.1)
        f, _ = self.pf.flujo_halpha_de_g3(_Objeto(None), {"flux_direct": "2202.3", "flux_fit": ""})
        self.assertAlmostEqual(f, 2202.3)

    def test_una_fuente_que_no_es_de_g2_para(self):
        with self.assertRaises(SystemExit):
            self.pf.flujo_halpha_de_g3(_Objeto("E3 99% upper limit (spec E3 v3)"), LINEA)


if __name__ == "__main__":
    unittest.main()
