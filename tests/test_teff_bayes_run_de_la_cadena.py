"""`teff_bayes.modelo_de_cadena` reconstruye una cadena sobre el run de MUSE en el que corrió (el `run` de su json), no
sobre el que declara `targets/` (2026-12-14). Hasta entonces tomaba el de `targets/`: en main, que apunta a los runs
viejos hasta la re-corrida final, la cadena del paper de ROXs 12 b (corrida sobre `ROXs12b_sin270_20261115`) se
reconstruía sobre `ROXs12b_invvar`, y su log L salía 0.557 por encima del de la cadena. Sin `run` en el json, todo es lo
de siempre (los argumentos y el run de `targets/`).

Con los datos reales: la cadena de referencia de ROXs 12 b de la versión del paper (`tests/_version_paper.py`) da su
`logl_max` exacto aunque `targets/` declare otro run, y una cadena del 24-10 sigue dando el suyo.
"""
import json
import unittest
from pathlib import Path
from unittest import mock

import pytest

from tests import _version_paper as vp
from tests._datos import CADENAS_DEL_PAPER, carga_script, raiz_proyecto

#: lo mínimo que lee `modelo_de_cadena` de un json de cadena `libre`
BASE = dict(etiqueta="ROXs12b_libre_avprimaria_s1", slug="ROXs12b", modo="libre", av="primaria", av_fija=None,
            semilla=1, mejor={"teff": 2600.0})


class PasaElRunTests(unittest.TestCase):
    """Con un `Modelo` y un `preparar` de mentira: el run viaja del json a los datos, y solo si el json lo trae."""

    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_modelo_de_cadena_pasa_el_run_solo_si_esta(self):
        visto = {}

        class Falso:
            nombres = ["teff"]

            def __init__(self, *args, **kw):
                visto.clear()
                visto.update(kw)

        with mock.patch.object(self.tb, "Modelo", Falso):
            self.tb.modelo_de_cadena(BASE)
            self.assertNotIn("run", visto)  # una cadena sin `run`, con los argumentos de siempre
            self.tb.modelo_de_cadena({**BASE, "run": "ROXs12b_otro"})
            self.assertEqual(visto["run"], "ROXs12b_otro")

    def test_segmentos_pasa_el_run_a_preparar(self):
        visto = {}

        def preparar(slug, modo, **kw):
            visto.clear()
            visto.update(kw)
            return {"run": kw.get("run", "el_de_targets")}

        with mock.patch("scripts.tipo_ir_plantillas.preparar", preparar), \
                mock.patch("scripts.ajuste_conjunto.segmentos_cgs", lambda slug, p: []):
            p, _ = self.tb._segmentos("ROXs12b")
            self.assertNotIn("run", visto)
            self.assertEqual(p["run"], "el_de_targets")
            p, _ = self.tb._segmentos("ROXs12b", run="ROXs12b_otro")
            self.assertEqual((visto["run"], p["run"]), ("ROXs12b_otro", "ROXs12b_otro"))


def _cadena(carpeta: Path, etiqueta: str):
    fs = sorted(Path(carpeta).expanduser().rglob(f"{etiqueta}.json"))
    return json.loads(fs[0].read_text()) if fs else None


@pytest.mark.external_data
@pytest.mark.slow
class DatosRealesTests(unittest.TestCase):
    """La cadena se reconstruye sobre su run: su `logl_max` sale exacto, sea cual sea el run de `targets/`."""

    @classmethod
    def setUpClass(cls):
        falta = vp.falta(raiz_proyecto())
        if falta:
            raise unittest.SkipTest(falta)
        cls.tb = carga_script("teff_bayes")
        cls.raiz_antes = cls.tb.ROOT
        cls.tb.fija_raiz(raiz_proyecto())

    @classmethod
    def tearDownClass(cls):
        cls.tb.fija_raiz(cls.raiz_antes)

    def _reproduce(self, d):
        mod, th = self.tb.modelo_de_cadena(d)
        self.assertEqual(mod.run, d["run"])
        ll = mod.loglike(th)
        self.assertLessEqual(abs(ll - d["logl_max"]), 1e-6 * max(1.0, abs(ll)), (ll, d["logl_max"]))

    def test_la_cadena_del_paper_da_su_logl(self):
        d = _cadena(vp.CADENAS_CON_PESO[0], "ROXs12b_libre_avprimaria_s1")
        self.assertIsNotNone(d)
        self.assertEqual(d["run"], vp.RUNS["ROXs12b"])
        self._reproduce(d)

    def test_una_cadena_del_24_10_tambien(self):
        d = _cadena(CADENAS_DEL_PAPER, "ROXs12b_libre_avprimaria_s1")
        if d is None:
            self.skipTest(f"sin las cadenas de {CADENAS_DEL_PAPER}")
        self._reproduce(d)


if __name__ == "__main__":
    unittest.main()
