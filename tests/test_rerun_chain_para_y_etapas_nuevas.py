"""`scripts/rerun_chain.py` tras el cambio 12 de la re-corrida final (2026-12-21).

Dos cosas:

1. **Las etapas nuevas en su sitio.** C1p (posicion del compañero con la PSF de C1, cambio 7) justo despues de C1 y
   antes de C1b, que ya la lee; E4r (rendimiento de Hα con la fuente de R, cambio 5) justo despues de E1, porque
   filtra la linea como E1, y antes de E3 y G2, que leen su rendimiento. Las dos son opcionales: solo corren si el
   run declara el knob que hace que alguien las lea (`companion_position_from = "psf"`, `h04r_apply_to_methods`).
2. **Para en la primera etapa que falle** (punto 16 de la auditoria del 2026-11-18): `rc != 0`, o `rc = 0` sin
   reescribir su QC. Lo que va detras no se lanza, y la bitacora lo dice.

Ninguna prueba corre una etapa de verdad: `subprocess.run` va pinchado, como en `tests/test_rerun_chain.py`.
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

#: comando (con {run}) -> QC relativo, para que el espia escriba el QC de la etapa que se lanza
_QC_DE = {" ".join(cmd): qc for _e, cmd, qc in RC.CADENA}


def _config(run_dir, **cfg):
    (run_dir / "config" / "config.json").write_text(json.dumps({"meta": {}, "config": cfg}), encoding="utf-8")


def _etapa_de(cmd, run_id="RUN_X"):
    clave = " ".join(cmd).replace(run_id, "{run}")
    return next(e for e, c, _q in RC.CADENA if " ".join(c) == clave)


def _corre(tmp, run_dir, argv, falla=None, sin_qc=None):
    """Corre el conductor con un espia que escribe el QC de cada etapa, salvo las que se piden rotas.

    ``falla``: etapa que sale con rc 2; ``sin_qc``: etapa que sale con rc 0 sin escribir su QC.
    Devuelve (rc, etapas lanzadas en orden, salida impresa).
    """
    lanzadas = []

    def espia(cmd, **_k):
        etapa = _etapa_de(cmd)
        lanzadas.append(etapa)
        if etapa == falla:
            return _Proc(2, "boom\n")
        if etapa != sin_qc:
            qc = run_dir / _QC_DE[" ".join(cmd).replace("RUN_X", "{run}")]
            qc.parent.mkdir(parents=True, exist_ok=True)
            qc.write_text("{}", encoding="utf-8")
            futuro = time.time() + 10
            os.utime(qc, (futuro, futuro))
        return _Proc(0)

    salida = io.StringIO()
    with contextlib.redirect_stdout(salida), mock.patch.object(RC.subprocess, "run", side_effect=espia):
        rc = RC.main(["--run-id", "RUN_X", "--project-root", tmp, *argv])
    return rc, lanzadas, salida.getvalue()


def _log(run_dir):
    return json.loads((run_dir / "logs" / "rerun_log.json").read_text(encoding="utf-8"))


class EtapasNuevasEnSuSitioTests(unittest.TestCase):
    def test_C1p_justo_despues_de_C1_y_antes_de_C1b_y_C2(self):
        ids = RC.IDS
        self.assertEqual(ids.index("C1p"), ids.index("C1") + 1)
        self.assertLess(ids.index("C1p"), ids.index("C1b"))
        self.assertLess(ids.index("C1p"), ids.index("C2"))

    def test_E4r_justo_despues_de_E1_y_antes_de_E3_y_G2(self):
        ids = RC.IDS
        self.assertEqual(ids.index("E4r"), ids.index("E1") + 1)
        self.assertLess(ids.index("D2"), ids.index("E4r"))
        self.assertLess(ids.index("E4r"), ids.index("E3"))
        self.assertLess(ids.index("E4r"), ids.index("G2"))

    def test_los_comandos_son_los_modulos_de_las_etapas(self):
        cmd = {e: " ".join(c) for e, c, _q in RC.CADENA}
        self.assertIn("musepipe.stages.stage_c1p_psf_position", cmd["C1p"])
        self.assertIn("musepipe.stages.stage_h04r_response_injection", cmd["E4r"])

    def test_las_dos_son_opcionales_en_el_conductor(self):
        self.assertIn("C1p", RC.APLICA)
        self.assertIn("E4r", RC.APLICA)


class C1pSoloConElKnobTests(unittest.TestCase):
    def test_sin_el_knob_no_corre_y_lo_dice(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,C1p"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["C1"])
            fila = next(f for f in _log(run_dir) if f["etapa"] == "C1p")
            self.assertIn("companion_position_from", fila["no_aplica"])

    def test_con_b3_no_corre(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            _config(run_dir, companion_position_from="b3")
            _rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1p"])
            self.assertEqual(lanzadas, [])

    def test_con_psf_corre_entre_C1_y_C1b(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp, qcs=("stages/stage_e01b_qc.json",))
            _config(run_dir, companion_position_from="psf")
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--hasta", "C1b"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["C1", "C1p", "C1b"])


class E4rSoloConElKnobTests(unittest.TestCase):
    def test_sin_el_knob_no_corre(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "E1,E4r,E3"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["E1", "E3"])
            fila = next(f for f in _log(run_dir) if f["etapa"] == "E4r")
            self.assertIn("h04r_apply_to_methods", fila["no_aplica"])

    def test_con_una_lista_vacia_no_corre(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            _config(run_dir, h04r_apply_to_methods=[])
            _rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "E4r"])
            self.assertEqual(lanzadas, [])

    def test_con_aperture_corre_entre_E1_y_E3(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            _config(run_dir, h04r_apply_to_methods=["aperture"])
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--desde", "E1", "--hasta", "E3"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["E1", "E4r", "E1b", "E2", "E3"])

    def test_un_valor_mal_formado_la_corre_para_que_ella_lo_rechace(self):
        """El conductor no carga la pila cientifica: la etapa es quien sabe que el valor no vale."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            _config(run_dir, h04r_apply_to_methods="aperture")
            _rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "E4r"])
            self.assertEqual(lanzadas, ["E4r"])

    def test_el_dry_run_las_marca_sin_los_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_falso(tmp)
            salida = io.StringIO()
            with contextlib.redirect_stdout(salida), mock.patch.object(RC.subprocess, "run") as corre:
                RC.main(["--run-id", "RUN_X", "--project-root", tmp, "--solo", "C1p,E4r", "--dry-run"])
            corre.assert_not_called()
            lineas = salida.getvalue().splitlines()
            for etapa, modulo in (("C1p", "stage_c1p"), ("E4r", "stage_h04r")):
                linea = next(l for l in lineas if modulo in l)
                self.assertIn("NO APL", linea, etapa)


class ParaEnElPrimerFalloTests(unittest.TestCase):
    def test_todo_bien_corre_todo_y_sale_con_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,04b,C2"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["C1", "04b", "C2"])
            self.assertFalse(any(f.get("para_la_cadena") for f in _log(run_dir)))

    def test_un_rc_distinto_de_0_para_lo_que_sigue(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, salida = _corre(tmp, run_dir, ["--solo", "C1,04b,C2,C3"], falla="04b")
            self.assertEqual(rc, 1)
            self.assertEqual(lanzadas, ["C1", "04b"])
            log = _log(run_dir)
            self.assertEqual([f["etapa"] for f in log], ["C1", "04b"])
            self.assertTrue(log[-1]["para_la_cadena"])
            self.assertEqual(log[-1]["no_corridas"], ["C2", "C3"])
            self.assertIn("PARADA en 04b", salida)

    def test_rc_0_sin_reescribir_el_qc_tambien_para(self):
        """La etapa no hizo nada: lo de detras correria sobre el producto de la pasada anterior."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, salida = _corre(tmp, run_dir, ["--solo", "C1,04b,C2"], sin_qc="C1")
            self.assertEqual(rc, 1)
            self.assertEqual(lanzadas, ["C1"])
            fila = _log(run_dir)[-1]
            self.assertEqual(fila["rc"], 0)
            self.assertFalse(fila["qc_reescrito"])
            self.assertEqual(fila["no_corridas"], ["04b", "C2"])
            self.assertIn("sin reescribir su QC", salida)

    def test_un_fallo_en_la_ultima_etapa_no_deja_nada_sin_correr(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,04b"], falla="04b")
            self.assertEqual(rc, 1)
            self.assertEqual(lanzadas, ["C1", "04b"])
            self.assertEqual(_log(run_dir)[-1]["no_corridas"], [])

    def test_las_que_no_aplican_no_cuentan_como_fallo(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,C1p,C1b,04b"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["C1", "04b"])

    def test_saltar_hechos_retoma_en_la_que_fallo(self):
        """Tras una parada, `--saltar-hechos` salta lo hecho y vuelve a lanzar la que fallo, y sigue."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            _corre(tmp, run_dir, ["--solo", "C1,04b,C2"], falla="04b")
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,04b,C2", "--saltar-hechos"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, ["04b", "C2"])

    def test_PARAR_sigue_siendo_una_parada_limpia(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_falso(tmp)
            (run_dir / "logs").mkdir()
            (run_dir / "logs" / "PARAR").write_text("", encoding="utf-8")
            rc, lanzadas, _ = _corre(tmp, run_dir, ["--solo", "C1,04b"])
            self.assertEqual(rc, 0)
            self.assertEqual(lanzadas, [])


if __name__ == "__main__":
    unittest.main()
