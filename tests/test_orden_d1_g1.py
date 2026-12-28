"""D1 corre después de G1, y G1 después de E4 (auditoría del 2026-11-18; decisión del autor del 2026-11-20).

D1 lee de G1 los pares de métodos validados y la correlación de los canales; G1 necesita la tabla de throughput
de E4. En `scripts/rerun_chain.py` D1 iba antes que G1, así que en un run nuevo D1 caía en silencio a
n_eff/n = 1 y a un solo par primario (los tres runs nuevos de noviembre de 2026, con rc = 0). Ahora la cadena los
ordena y D1, en su ruta de ejecución, para si no hay un G1 de esta pasada.
"""

import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path

from musepipe.stages.stage_x10_compare import require_fresh_g1, stage_x10_paths

ROOT = Path(__file__).resolve().parents[1]


def _cadena():
    spec = importlib.util.spec_from_file_location("rerun_chain_orden", ROOT / "scripts" / "rerun_chain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.IDS)


class OrdenDeLaCadenaTests(unittest.TestCase):
    def test_e4_then_g1_then_d1_then_d2_then_e1(self):
        ids = _cadena()
        pos = {e: ids.index(e) for e in ("C6", "E4", "G1", "D1", "D2", "E1", "E3")}
        self.assertLess(pos["C6"], pos["E4"])
        self.assertLess(pos["E4"], pos["G1"])
        self.assertLess(pos["G1"], pos["D1"])
        self.assertLess(pos["D1"], pos["D2"])
        self.assertLess(pos["D2"], pos["E1"])
        self.assertLess(pos["E4"], pos["E3"])


class D1RequiereG1Tests(unittest.TestCase):
    def _paths(self, root):
        paths = stage_x10_paths("RUN_X", root)
        paths["paths"].stage_dir.mkdir(parents=True)
        paths["paths"].table_dir.mkdir(parents=True)
        return paths

    def test_without_g1_d1_stops(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "needs this run's G1"):
                require_fresh_g1({"x10_primary_pairs": "from_g1"}, self._paths(root))

    def test_declared_pairs_do_not_need_g1(self):
        with tempfile.TemporaryDirectory() as root:
            require_fresh_g1({"x10_primary_pairs": [["psffit", "aperture"]]}, self._paths(root))

    def test_a_g1_older_than_e4_is_from_another_pass(self):
        with tempfile.TemporaryDirectory() as root:
            paths = self._paths(root)
            g1 = Path(paths["stage_g1_qc_json"])
            e4 = paths["paths"].table_dir / "injection_throughput_by_method.csv"
            g1.write_text("{}")
            e4.write_text("method\n")
            ahora = time.time()
            os.utime(g1, (ahora - 3600, ahora - 3600))
            with self.assertRaisesRegex(RuntimeError, "older than E4"):
                require_fresh_g1({}, paths)
            os.utime(g1, (ahora + 10, ahora + 10))
            require_fresh_g1({}, paths)


if __name__ == "__main__":
    unittest.main()
