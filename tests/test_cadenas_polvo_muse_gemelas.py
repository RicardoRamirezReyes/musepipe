"""`scripts/cadenas_polvo_muse.py` (2026-11-14): el conjunto de cadenas del paper con el exceso de polvo también en
MUSE (decisión del autor, «Sí, en todos»), y la guarda `teff_bayes.forma_polvo`.

Sin datos: unas carpetas de mentira con cadenas originales (como las de un espejo del peso, con `_etiqueta_gemela`) y
gemelas con `polvo_en_muse`. Se prueba que cada cadena que puede llevar el término entra con su única gemela, con el
nombre y la etiqueta de la original; que lo que no puede llevarlo (solo MUSE, solo IR, r_K = 0) va tal cual; que una
cadena sin gemela, con dos, o con una de otro peso u otra configuración NO entra (y va a `faltan`); que no pisa una
salida que ya existe; que `forma_polvo` se para si un conjunto mezcla las dos formas y que `forma_peso` la llama salvo
con `mezcla_polvo=True`; y que la gemela del peso de `cadenas_con_peso` compara también el polvo.
"""
import json
import tempfile
import unittest
from pathlib import Path

from tests._datos import carga_script

#: un json de cadena del paper (como el de `tests/test_cadenas_con_peso_gemelas.py`), en un espejo del peso
PAPER = dict(etiqueta="ROXs12b_libre_avprimaria_s1", slug="ROXs12b", run="ROXs12b_invvar", modo="libre",
             av="primaria", av_fija=None, rejilla="btsettl", datos="todo", r_analisis=500, nodos_interpolados=[],
             ejes={}, tracks=None, nlive=800, semilla=1, ndim=12, nombres=[], segundos=1.0, ncall=1, logz=-1.0,
             logz_err=0.1, logl_max=-1.0, chi2nu_mejor={}, chi2nu_mejor_inflado={}, mejor={}, verdad=None,
             posterior={}, n_puntos={}, banda_una_vez=True)


def _pon(carpeta, d, nombre=None):
    """Escribe el json de `d` (con el nombre de su etiqueta) y un npz de mentira al lado."""
    carpeta.mkdir(parents=True, exist_ok=True)
    f = carpeta / f"{nombre or d['etiqueta']}.json"
    f.write_text(json.dumps(d))
    f.with_suffix(".npz").write_bytes(b"npz de " + d["etiqueta"].encode())
    return f


def _espejo(av_fija=None, etiqueta="ROXs12b_libre_avprimaria_s1", **kw):
    """Una cadena de un espejo del peso: con la etiqueta de la original y la suya en `_etiqueta_gemela`."""
    suya = etiqueta.replace("_s1", "_bandaunavez_s1")
    return dict(PAPER, av_fija=av_fija, etiqueta=etiqueta, _etiqueta_gemela=suya, **kw)


def _gemela(av_fija=None, etiqueta="ROXs12b_libre_avprimaria_bandaunavez_polvomuse_s1", **kw):
    return dict(PAPER, av_fija=av_fija, etiqueta=etiqueta, polvo_en_muse=True, logz=-0.5, **kw)


class ArmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm = carga_script("cadenas_polvo_muse")
        cls.tb = carga_script("teff_bayes")

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.base = Path(self._t.name)
        o, g = self.base / "orig" / "A1" / "res", self.base / "lote" / "res"
        e18, e25, e30 = ("ROXs12b_libre_avprimaria_avfija%s_s1" % x for x in ("1.8", "2.5", "3"))
        self.orig = {
            "buena": _pon(o, _espejo()),
            "muse": _pon(o, dict(PAPER, datos="muse", banda_una_vez=False, etiqueta="ROXs12b_libre_avprimaria_solomuse_s1")),
            "ir": _pon(o, _espejo(datos="ir", etiqueta="ROXs12b_libre_avprimaria_soloir_s1")),
            "rk0": _pon(o, _espejo(rk_fijo=0.0, etiqueta="ROXs12b_libre_avprimaria_rk0_s1")),
            "sin_gemela": _pon(o, _espejo(av_fija=1.8, etiqueta=e18)),
            "dos_gemelas": _pon(o, _espejo(av_fija=2.5, etiqueta=e25)),
            "otro_peso": _pon(o, _espejo(av_fija=3.0, etiqueta=e30)),
            # una original sin peso (no viene de un espejo): su etiqueta verdadera es la suya
            "sin_peso": _pon(self.base / "orig" / "B", dict(PAPER, banda_una_vez=False, slug="ROXs42Bb",
                                                           run="ROXs42Bb_sinbanda_20261111",
                                                           etiqueta="ROXs42Bb_libre_avprimaria_nlive800_s1")),
        }
        self.gem = {
            "buena": _pon(g / "x", _gemela()),
            # la gemela de `otro_peso` está corrida sin el peso: otra configuración
            "otro_peso": _pon(g / "x", _gemela(av_fija=3.0, banda_una_vez=False,
                                               etiqueta="ROXs12b_libre_avprimaria_avfija3_bandaunavez_polvomuse_s1")),
            "sin_peso": _pon(g / "x", _gemela(banda_una_vez=False, slug="ROXs42Bb", run="ROXs42Bb_sinbanda_20261111",
                                              etiqueta="ROXs42Bb_libre_avprimaria_polvomuse_s1")),
        }
        for sub in ("y", "z"):
            _pon(g / sub, _gemela(av_fija=2.5, etiqueta="ROXs12b_libre_avprimaria_avfija2.5_bandaunavez_polvomuse_s1"))
        # el humo de un lote: la gemela que le falta a `sin_gemela`, con 30 puntos vivos
        _pon(g / "humo", _gemela(av_fija=1.8, nlive=30, etiqueta="ROXs12b_libre_avprimaria_avfija1.8_bandaunavez_polvomuse_s1"))
        self.salida = self.base / "con_polvo"
        self.inf = self.pm.arma([self.base / "orig"], [self.base / "lote"], self.salida, base=self.base)
        self.dest = self.salida / "orig" / "A1" / "res"

    def tearDown(self):
        self._t.cleanup()

    def test_cuentas(self):
        self.assertEqual((self.inf["n_gemelas"], self.inf["n_iguales"], self.inf["n_faltan"]), (2, 3, 3))
        faltan = {Path(x["json"]).stem: x["porque"] for x in self.inf["faltan"]}
        self.assertEqual(faltan["ROXs12b_libre_avprimaria_avfija1.8_s1"], "0 gemelas")
        self.assertEqual(faltan["ROXs12b_libre_avprimaria_avfija2.5_s1"], "2 gemelas")
        self.assertIn("banda_una_vez", faltan["ROXs12b_libre_avprimaria_avfija3_s1"])
        self.assertTrue((self.salida / "cadenas_polvo_muse.json").exists())

    def test_la_gemela_entra_con_el_nombre_de_la_original(self):
        f = self.dest / self.orig["buena"].name
        d = json.loads(f.read_text())
        self.assertEqual(d["etiqueta"], "ROXs12b_libre_avprimaria_s1")
        self.assertTrue(d["polvo_en_muse"])
        self.assertEqual(d["_etiqueta_polvo"], "ROXs12b_libre_avprimaria_bandaunavez_polvomuse_s1")
        self.assertEqual(Path(d["_polvo"]), self.gem["buena"])
        self.assertEqual(Path(d["_polvo_de"]), self.orig["buena"])
        self.assertEqual(f.with_suffix(".npz").resolve(), self.gem["buena"].with_suffix(".npz").resolve())

    def test_sin_peso_y_etiqueta_vieja(self):
        d = json.loads((self.salida / "orig" / "B" / self.orig["sin_peso"].name).read_text())
        self.assertTrue(d["polvo_en_muse"])
        self.assertEqual(d["etiqueta"], "ROXs42Bb_libre_avprimaria_nlive800_s1")

    def test_lo_que_no_puede_llevarlo_va_tal_cual(self):
        for k in ("muse", "ir", "rk0"):
            d = json.loads((self.dest / self.orig[k].name).read_text())
            self.assertFalse(d.get("polvo_en_muse", False), k)
            self.assertNotIn("_polvo", d, k)

    def test_lo_que_falta_no_entra(self):
        for k in ("sin_gemela", "dos_gemelas", "otro_peso"):
            self.assertFalse((self.dest / self.orig[k].name).exists(), k)

    def test_el_conjunto_tiene_una_sola_forma(self):
        ds = [json.loads(f.read_text()) for f in self.salida.rglob("*.json") if f.name != "cadenas_polvo_muse.json"]
        self.assertEqual(self.tb.forma_polvo(ds), self.tb.CON_POLVO_MUSE)

    def test_no_pisa(self):
        with self.assertRaises(SystemExit):
            self.pm.arma([self.base / "orig"], [self.base / "lote"], self.salida, base=self.base)


class FormaPolvoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")
        cls.cp = carga_script("cadenas_con_peso")

    def test_una_sola_forma(self):
        tb = self.tb
        con, sin = dict(PAPER, polvo_en_muse=True), dict(PAPER)
        muse = dict(PAPER, datos="muse")                      # no puede llevarlo: no cuenta
        self.assertEqual(tb.forma_polvo([con, muse]), tb.CON_POLVO_MUSE)
        self.assertEqual(tb.forma_polvo([sin, muse]), tb.SIN_POLVO_MUSE)
        self.assertIsNone(tb.forma_polvo([muse, dict(PAPER, modo="evo_solo"), dict(PAPER, rk_fijo=0.0)]))
        with self.assertRaises(SystemExit):
            tb.forma_polvo([con, sin])

    def test_forma_peso_la_llama(self):
        tb = self.tb
        con, sin = dict(PAPER, polvo_en_muse=True), dict(PAPER)
        with self.assertRaises(SystemExit):
            tb.forma_peso([con, sin])
        # la comparación del D.14 mezcla a propósito; la forma del peso sigue igual
        self.assertEqual(tb.forma_peso([con, sin], mezcla_polvo=True), tb.CON_PESO)

    def test_ya_no_es_variante(self):
        tb = self.tb
        d = dict(PAPER, polvo_en_muse=True)
        self.assertFalse(tb._es_variante(d))
        self.assertTrue(tb._de_la_tabla(d))

    def test_la_gemela_del_peso_compara_el_polvo(self):
        a, b = self.cp.configuracion(dict(PAPER)), self.cp.configuracion(dict(PAPER, polvo_en_muse=True))
        self.assertNotEqual(a, b)
        self.assertIs(a["polvo_en_muse"], False)


if __name__ == "__main__":
    unittest.main()
