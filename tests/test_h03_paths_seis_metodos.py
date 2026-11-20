"""E3 resuelve el producto calibrado de los seis métodos que entrega D2.

Sin `sgf` y `lpm` en `stage_h03_paths`, la sigma del límite de esos dos métodos caía a la tabla de E1, que solo
trae el ancho de plantilla que E1 prefirió: en ROXs12b_sin270_20261115 (2026-11-16) E1 prefirió 2× LSF y E3 se
cayó al pedir 1×. El arreglo vivía sin commit en el worktree de la cadena del paper.
"""

import tempfile
import unittest

from musepipe.stages.stage_h03_limits import _product_path_for_method, stage_h03_paths
from musepipe.stages.stage_x10_compare import METHOD_ORDER


class H03PathsSixMethodsTests(unittest.TestCase):
    def test_every_delivered_method_has_its_calibrated_product(self):
        with tempfile.TemporaryDirectory() as root:
            paths = stage_h03_paths("RUN_X", root)
            for method in METHOD_ORDER:
                with self.subTest(method=method):
                    path = _product_path_for_method(paths, method)
                    self.assertIsNotNone(path)
                    self.assertEqual(path.name, f"spec_calibrated_{method}_object.fits")


if __name__ == "__main__":
    unittest.main()
