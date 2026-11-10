"""`write_json` atómico y el sello de código en los QC (auditoría del 2026-11-09, procedimiento 2 y 5).

- Ningún QC grababa el código que lo escribió: A4 y D2 de los runs del paper se re-escribieron el 11-09 con
  código sin commit, y nada en el QC lo decía. Ahora todo QC (`*_qc.json` o un nombre de QC del
  `stage_registry`) lleva `code_provenance`: versión, commit y si había cambios sin commit.
- `write_json` abría el destino en "w": un fallo a mitad dejaba un QC truncado. Ahora escribe a un temporal y lo
  cambia con `os.replace`; si algo falla, el fichero anterior queda intacto.
"""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from musepipe import __version__
from musepipe.io import (
    CODE_PROVENANCE_KEY,
    code_provenance,
    is_qc_path,
    write_json,
)
from musepipe.report import write_json_deterministic
from musepipe.stage_registry import STAGES


class FormatoTests(unittest.TestCase):
    """Fuera de los QC, el texto es el de los `json.dumps` que sustituye, byte a byte."""

    def test_mismo_texto_que_json_dumps(self):
        payload = {"b": 1, "a": [1.5, None, "x"], "c": {"d": float("nan")}}
        casos = [
            ({}, json.dumps(payload, indent=2)),
            ({"indent": 1, "default": str}, json.dumps(payload, indent=1, default=str)),
            ({"trailing_newline": True}, json.dumps(payload, indent=2) + "\n"),
            ({"sort_keys": True, "trailing_newline": True}, json.dumps(payload, indent=2, sort_keys=True) + "\n"),
        ]
        with tempfile.TemporaryDirectory() as d:
            for kw, esperado in casos:
                with self.subTest(kw=kw):
                    p = Path(d) / "producto.json"
                    write_json(p, payload, **kw)
                    self.assertEqual(p.read_text(encoding="utf-8"), esperado)


class SelloTests(unittest.TestCase):
    def test_el_qc_lleva_el_codigo(self):
        prov = code_provenance()
        self.assertEqual(prov["musepipe_version"], __version__)
        if prov["git_commit"] is not None:  # fuera de un checkout de git no se inventa
            self.assertRegex(prov["git_commit"], r"^[0-9a-f]{40}$")
            self.assertIn(prov["git_dirty"], (True, False, None))  # None: git status no respondió a tiempo
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stage_x99_qc.json"
            qc = {"status": "green"}
            write_json(p, qc)
            leido = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(leido[CODE_PROVENANCE_KEY], prov)
        self.assertEqual(qc, {"status": "green"}, "el dict del llamador no se toca")

    def test_un_producto_que_no_es_qc_no_lleva_sello(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "psf_model.json"
            write_json(p, {"a": 1})
            self.assertNotIn(CODE_PROVENANCE_KEY, json.loads(p.read_text(encoding="utf-8")))

    def test_reescribir_un_qc_pone_el_sello_del_codigo_de_ahora(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stage00q_qc.json"
            p.write_text(json.dumps({"m3_flux": {}, CODE_PROVENANCE_KEY: {"git_commit": "viejo"}}), encoding="utf-8")
            qc = json.loads(p.read_text(encoding="utf-8"))
            write_json(p, qc, indent=2, trailing_newline=True)
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))[CODE_PROVENANCE_KEY], code_provenance())

    def test_todos_los_qc_del_registro_se_sellan(self):
        nombres = {Path(q).name for st in STAGES for q in (st.qc_paths or ())}
        self.assertTrue(nombres)
        self.assertEqual([n for n in nombres if not is_qc_path(n)], [])
        # los tres que no acaban en _qc.json (F1, G4, G5) también
        for n in ("run_summary.json", "stage_g4_classification.json", "characterization_summary.json"):
            with self.subTest(n=n):
                self.assertIn(n, nombres)
                self.assertTrue(is_qc_path(n))

    def test_el_escritor_determinista_de_f1_tambien_sella(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report" / "run_summary.json"
            write_json_deterministic(p, {"z": 1, "a": 2})
            texto = p.read_text(encoding="utf-8")
        leido = json.loads(texto)
        self.assertEqual(leido[CODE_PROVENANCE_KEY], code_provenance())
        self.assertEqual(list(leido), sorted(leido), "sigue ordenado")
        self.assertTrue(texto.endswith("}\n"))


class AtomicidadTests(unittest.TestCase):
    def test_un_fallo_a_mitad_deja_el_fichero_anterior(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stage_x99_qc.json"
            write_json(p, {"bueno": 1})
            antes = p.read_bytes()
            with self.assertRaises(TypeError):
                write_json(p, {"malo": object()})  # no serializable
            self.assertEqual(p.read_bytes(), antes)
            self.assertEqual(sorted(x.name for x in Path(d).iterdir()), ["stage_x99_qc.json"], "sin temporales")

    def test_escribe_a_traves_de_un_enlace(self):
        with tempfile.TemporaryDirectory() as d:
            real = Path(d) / "real.json"
            real.write_text("{}", encoding="utf-8")
            enlace = Path(d) / "enlace.json"
            enlace.symlink_to(real)
            write_json(enlace, {"a": 1})
            self.assertTrue(enlace.is_symlink(), "el enlace sigue siendo un enlace")
            self.assertEqual(json.loads(real.read_text(encoding="utf-8")), {"a": 1})

    def test_conserva_los_permisos_de_un_fichero_existente(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text("{}", encoding="utf-8")
            os.chmod(p, 0o640)
            write_json(p, {"a": 1})
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o640)

    def test_un_fichero_nuevo_respeta_la_umask(self):
        with tempfile.TemporaryDirectory() as d:
            umask = os.umask(0o022)
            try:
                p = Path(d) / "nuevo.json"
                write_json(p, {"a": 1})
            finally:
                os.umask(umask)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)


if __name__ == "__main__":
    unittest.main()
