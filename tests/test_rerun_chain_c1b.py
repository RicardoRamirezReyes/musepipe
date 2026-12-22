"""C1b en la cadena de `scripts/rerun_chain.py`, después de C1 y solo en los runs que la tienen.

C3 (`optimal_psfsub`) consume el cubo de C1b si existe. Sin C1b en la cadena, re-correr desde C1 dejaba a C3 sobre
el cubo restado con la PSF vieja; el lote de la re-corrida del 2026-11-21 la corrió aparte por eso. Es opcional en el
registro: un run que nunca la tuvo la salta, y lo deja escrito en la bitácora.
"""
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.test_rerun_chain import RC, _Proc, _run_falso


#: comando (con {run}) -> QC relativo de la etapa
_QC_DE = {" ".join(cmd): qc for _e, cmd, qc in RC.CADENA}


def _corre(tmp, argv):
    vistos = []

    def espia(cmd, **_k):
        vistos.append(" ".join(cmd))
        # Desde el cambio 12 de la re-corrida final (autor, 21-12) la cadena para si una etapa no
        # reescribe su QC: el espia lo escribe, como una etapa que termina bien.
        qc = Path(tmp) / "runs" / "RUN_X" / _QC_DE[" ".join(cmd).replace("RUN_X", "{run}")]
        qc.parent.mkdir(parents=True, exist_ok=True)
        qc.write_text("{}", encoding="utf-8")
        futuro = time.time() + 10
        os.utime(qc, (futuro, futuro))
        return _Proc(0)

    with mock.patch.object(RC.subprocess, "run", side_effect=espia):
        rc = RC.main(["--run-id", "RUN_X", "--project-root", tmp, *argv])
    return rc, vistos


class C1bEnLaCadenaTests(unittest.TestCase):
    def test_va_despues_de_C1_y_antes_de_C3(self):
        # Desde el cambio 12 de la re-corrida final (autor, 21-12), C1p va entre C1 y C1b, porque C1b
        # lee la posicion que escribe C1p: C1b va justo despues de C1p.
        self.assertEqual(RC.IDS.index("C1b"), RC.IDS.index("C1p") + 1)
        self.assertLess(RC.IDS.index("C1b"), RC.IDS.index("C3"))

    def test_un_run_sin_C1b_no_la_lanza_y_lo_dice(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, vistos = _corre(tmp, ["--solo", "C1,C1b"])
            self.assertEqual(rc, 0)
            self.assertFalse(any("stage_e01b_perobs_subtract" in c for c in vistos))
            self.assertTrue(any("stage_e01_psf" in c for c in vistos))
            log = json.loads((run_dir / "logs" / "rerun_log.json").read_text(encoding="utf-8"))
            fila = next(f for f in log if f["etapa"] == "C1b")
            self.assertIn("no tiene C1b", fila["no_aplica"])
            self.assertFalse(fila["qc_reescrito"])

    def test_un_run_con_C1b_la_lanza(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_falso(tmp, qcs=("stages/stage_e01b_qc.json",))
            _rc, vistos = _corre(tmp, ["--solo", "C1,C1b"])
            self.assertEqual(len(vistos), 2)
            self.assertIn("stage_e01_psf", vistos[0])
            self.assertIn("stage_e01b_perobs_subtract", vistos[1])

    def test_con_solo_el_cubo_tambien_la_lanza(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_falso(tmp, qcs=("stages/cube_psfsub_perobs.fits",))
            _rc, vistos = _corre(tmp, ["--solo", "C1b"])
            self.assertEqual(len(vistos), 1)

    def test_si_C3_no_usa_su_cubo_no_la_lanza(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp, qcs=("stages/stage_e01b_qc.json",))
            cfg = run_dir / "config" / "config.json"
            cfg.write_text(json.dumps({"meta": {}, "config": {"x02_psfsub_per_observation": False}}),
                           encoding="utf-8")
            _rc, vistos = _corre(tmp, ["--solo", "C1b"])
            self.assertEqual(vistos, [])

    def test_el_dry_run_marca_la_que_no_aplica(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_falso(tmp)
            salida = io.StringIO()
            with contextlib.redirect_stdout(salida), mock.patch.object(RC.subprocess, "run") as corre:
                RC.main(["--run-id", "RUN_X", "--project-root", tmp, "--solo", "C1,C1b", "--dry-run"])
            corre.assert_not_called()
            linea = next(l for l in salida.getvalue().splitlines() if "C1b" in l and "stage_e01b" in l)
            self.assertIn("NO APL", linea)


if __name__ == "__main__":
    unittest.main()
