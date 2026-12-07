"""El factor de la línea de `scripts/suelo_cromosferico.py` (autor 2026-12-02: la corrección de la noche mala de
ROXs 12 b, `MUSE_FACTOR_LINEA`). Sin la variable, `factor_linea` es 1.0 y `lacc_hal` da lo de siempre; con ella, la
L_acc de una detección se multiplica por factor^a, con la `a` de la relación del run; un límite no cambia."""
import math
import os
import unittest
from unittest import mock

import pytest

from tests._datos import carga_script, requiere

sc = carga_script("suelo_cromosferico")


class FactorLinea(unittest.TestCase):
    def test_sin_variable_es_uno(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MUSE_FACTOR_LINEA", None)
            self.assertEqual(sc.factor_linea("ROXs12b_sin270_20261115"), 1.0)

    def test_lee_su_run_y_no_otro(self):
        with mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": "A:1.5, B:2.0"}):
            self.assertEqual(sc.factor_linea("A"), 1.5)
            self.assertEqual(sc.factor_linea("B"), 2.0)
            self.assertEqual(sc.factor_linea("C"), 1.0)


@pytest.mark.external_data
@requiere("runs")
class FactorEnLaccHal(unittest.TestCase):
    RUN = "ROXs12b_sin270_20261115"

    def test_escala_la_deteccion_con_a(self):
        from musepipe.config import load_run_config
        with mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": ""}):
            base, tipo = sc.lacc_hal(self.RUN)
        if tipo != "detection":
            self.skipTest("el run no tiene detección")
        with mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": f"{self.RUN}:1.04651"}):
            corr, _ = sc.lacc_hal(self.RUN)
        a = float(load_run_config(self.RUN).config["h03_lacc_lha_a"])
        self.assertAlmostEqual(math.log10(corr / base), a * math.log10(1.04651), places=12)


if __name__ == "__main__":
    unittest.main()
