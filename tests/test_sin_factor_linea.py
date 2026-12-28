"""`MUSE_FACTOR_LINEA` ya no existe (cambio 10 de la re-corrida final).

La corrección de la noche mala de ROXs 12 b (2026-12-02: la línea del PSF fit / 0.95556) vivía solo en esa variable de
entorno, que los scripts del paper leían para multiplicar el flujo de la línea detectada por f y L_acc y Ṁ por f^a. Con
C2 por exposición dividida por R la lleva la cadena: sin la variable, las cifras salen de la cadena; con ella, error.

Sintéticos: el guardián; `suelo_cromosferico.lacc_hal`, `paper_figures._mdot_de_este_trabajo`,
`paper_cifras_extincion.cotas_de_lineas` y `otras_lineas_lacc.objeto` dan lo de la cadena sin la variable y paran con
ella; y ningún script vuelve a leer la variable fuera del guardián.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._datos import carga_script

REPO = Path(__file__).resolve().parents[1]
ENV = "MUSE_FACTOR_LINEA"
VALOR = "ROXs12b_sin270_20261115:1.04651"

sc = carga_script("suelo_cromosferico")


def _sin_variable():
    entorno = {k: v for k, v in os.environ.items() if k != ENV}
    return mock.patch.dict(os.environ, entorno, clear=True)


def _con_variable(valor=VALOR):
    return mock.patch.dict(os.environ, {ENV: valor})


class GuardianTests(unittest.TestCase):
    def test_without_the_variable_or_empty_nothing_happens(self):
        with _sin_variable():
            sc.sin_factor_linea()
        with _con_variable("  "):
            sc.sin_factor_linea()

    def test_with_the_variable_it_stops(self):
        with _con_variable(), self.assertRaisesRegex(RuntimeError, ENV):
            sc.sin_factor_linea()


class LaccHalTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        st = self.root / "runs" / "syn" / "stages"
        st.mkdir(parents=True)
        (st / "stage_g3_qc.json").write_text(json.dumps(
            {"mdot_label": "empirical_inference", "combined_accretion": {"l_acc_lsun": 3.2e-7}}))

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_detection_is_g3_as_is(self):
        with _sin_variable():
            self.assertEqual(sc.lacc_hal("syn", root=self.root), (3.2e-7, "detection"))

    def test_with_the_variable_it_stops(self):
        with _con_variable(), self.assertRaisesRegex(RuntimeError, ENV):
            sc.lacc_hal("syn", root=self.root)


class _Objeto:
    """Lo que los scripts del paper leen de un objeto, sin runs/."""

    def __init__(self):
        self.nombre, self.run_id, self.slug = "prueba", "syn", "syn"
        self.config = {"h03_companion_mass_msun": 0.0167, "h03_lacc_lha_a": 1.13, "h03_lacc_lha_b": 1.74,
                       "h03_flux_unit_cgs": 1e-20}
        self._qc = {"stage_g3_qc.json": {"mdot_p50_msun_yr": 1.6e-13, "mdot_label": "empirical_inference",
                                         "combined_accretion": {"l_acc_lsun": 3.2e-7, "kind": "detection"}},
                    "stage_h01_qc.json": {"verdict": {"verdict": "detection"}},
                    "stage_g2_qc.json": {"rule": "spec_G2_v4"}}
        self._filas = {"g3_physical_properties.csv": [{"property": "mdot", "label": "empirical_inference",
                                                       "err_stat_lo": "6e-14", "err_stat_hi": "4.4e-13"}],
                       "g2_line_measurements.csv": [{"name": "Halpha", "status": "detected", "rest_A": "6562.8",
                                                     "flux_direct": "2230.0"}]}

    def qc(self, nombre):
        return self._qc[nombre]

    def filas(self, nombre):
        return self._filas[nombre]


class PaperScriptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = carga_script("paper_figures")
        cls.ext = carga_script("paper_cifras_extincion")
        cls.otras = carga_script("otras_lineas_lacc")

    def test_the_mdot_figure_is_g3_as_is(self):
        with _sin_variable():
            r = self.pf._mdot_de_este_trabajo(_Objeto())
        self.assertEqual((r["mdot"], r["lo"], r["hi"], r["limite"]), (1.6e-13, 6e-14, 4.4e-13, False))
        with _con_variable(), self.assertRaisesRegex(RuntimeError, ENV):
            self.pf._mdot_de_este_trabajo(_Objeto())

    def test_the_extinction_bounds_stop_with_the_variable(self):
        with _con_variable(), self.assertRaisesRegex(RuntimeError, ENV):
            self.ext.cotas_de_lineas(_Objeto(), None)

    def test_the_other_lines_stop_with_the_variable(self):
        with _con_variable(), self.assertRaisesRegex(RuntimeError, ENV):
            self.otras.objeto(_Objeto(), {})


class NoOneReadsItTests(unittest.TestCase):
    def test_only_the_guardian_reads_the_variable(self):
        malas = []
        for f in sorted((REPO / "scripts").glob("*.py")) + sorted((REPO / "musepipe").rglob("*.py")):
            texto = f.read_text(encoding="utf-8")
            for n, linea in enumerate(texto.splitlines(), 1):
                if re.search(r"\bfactor_linea\(", linea) and "sin_factor_linea(" not in linea:
                    malas.append(f"{f.relative_to(REPO)}:{n}")
                if "environ" in linea and ENV in linea:
                    malas.append(f"{f.relative_to(REPO)}:{n}")
        self.assertEqual(malas, [])
        self.assertIn("FACTOR_LINEA_ENV", (REPO / "scripts" / "suelo_cromosferico.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
