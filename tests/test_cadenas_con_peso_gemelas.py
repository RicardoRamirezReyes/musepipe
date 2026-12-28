"""`scripts/cadenas_con_peso.py` (2026-11-05): el conjunto de cadenas del paper con el peso por banda.

Sin datos: unas carpetas de mentira con cadenas originales y gemelas. Se prueba que cada cadena que ve el IR entra con
su única gemela, con el nombre y la etiqueta de la original; que lo que no ve el IR va tal cual; que una cadena sin
gemela, con dos o con una de otra configuración NO entra (y va a `faltan`); que el humo de los lotes no cuenta; que las
etiquetas viejas con `_nlive<N>` se emparejan; que no pisa una salida que ya existe; y que `teff_cifras_texto.Cadenas`
lee el resultado por la etiqueta de la original, con la forma con peso.
"""
import json
import tempfile
import unittest
from pathlib import Path

from tests._datos import carga_script

#: un json de cadena del paper, con las claves que llevan (las de `tests/test_teff_bayes_variantes.py`)
PAPER = dict(etiqueta="ROXs12b_libre_avprimaria_s1", slug="ROXs12b", run="ROXs12b_invvar", modo="libre",
             av="primaria", av_fija=None, rejilla="btsettl", datos="todo", r_analisis=500, nodos_interpolados=[],
             ejes={}, tracks=None, nlive=500, semilla=1, ndim=12, nombres=[], segundos=1.0, ncall=1, logz=-1.0,
             logz_err=0.1, logl_max=-1.0, chi2nu_mejor={}, chi2nu_mejor_inflado={}, mejor={}, verdad=None,
             posterior={}, n_puntos={})


def _pon(carpeta, d, nombre=None):
    """Escribe el json de `d` (con el nombre de su etiqueta) y un npz de mentira al lado."""
    carpeta.mkdir(parents=True, exist_ok=True)
    f = carpeta / f"{nombre or d['etiqueta']}.json"
    f.write_text(json.dumps(d))
    f.with_suffix(".npz").write_bytes(b"npz de " + d["etiqueta"].encode())
    return f


class ArmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = carga_script("cadenas_con_peso")
        cls.tc = carga_script("teff_cifras_texto")

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.base = Path(self._t.name)
        o, g = self.base / "orig" / "A1" / "res", self.base / "lote" / "res"
        self.orig = {
            "buena": _pon(o, dict(PAPER)),
            "muse": _pon(o, dict(PAPER, datos="muse", etiqueta="ROXs12b_libre_avprimaria_solomuse_s1")),
            "sin_gemela": _pon(o, dict(PAPER, av_fija=1.8, etiqueta="ROXs12b_libre_avprimaria_avfija1.8_s1")),
            "otra_config": _pon(o, dict(PAPER, av_fija=3.0, etiqueta="ROXs12b_libre_avprimaria_avfija3_s1")),
            "dos_gemelas": _pon(o, dict(PAPER, av_fija=2.5, etiqueta="ROXs12b_libre_avprimaria_avfija2.5_s1")),
            "vieja": _pon(o, dict(PAPER, slug="ROXs42Bb", run="ROXs42Bb_invvar",
                                  etiqueta="ROXs42Bb_libre_avprimaria_nlive500_s1")),
        }
        peso = dict(banda_una_vez=True, degrada="cuadratura", logz=-2.0)
        self.gem = {
            "buena": _pon(g / "x", dict(PAPER, **peso, etiqueta="ROXs12b_libre_avprimaria_bandaunavez_s1")),
            "otra_config": _pon(g / "x", dict(PAPER, **peso, av_fija=3.0, nlive=250,
                                              etiqueta="ROXs12b_libre_avprimaria_avfija3_bandaunavez_s1")),
            "vieja": _pon(g / "x", dict(PAPER, **peso, slug="ROXs42Bb", run="ROXs42Bb_invvar",
                                        etiqueta="ROXs42Bb_libre_avprimaria_bandaunavez_s1")),
        }
        for sub in ("y", "z"):
            _pon(g / sub, dict(PAPER, **peso, av_fija=2.5, etiqueta="ROXs12b_libre_avprimaria_avfija2.5_bandaunavez_s1"))
        # el humo de un lote: la misma etiqueta que la gemela que le falta a `sin_gemela`, con 30 puntos vivos
        _pon(g / "humo", dict(PAPER, **peso, av_fija=1.8, nlive=30, etiqueta="ROXs12b_libre_avprimaria_avfija1.8_bandaunavez_s1"))
        self.salida = self.base / "con_peso"
        self.inf = self.cp.arma([self.base / "orig"], [self.base / "lote"], self.salida, base=self.base)
        self.dest = self.salida / "orig" / "A1" / "res"

    def tearDown(self):
        self._t.cleanup()

    def test_cuentas(self):
        self.assertEqual((self.inf["n_gemelas"], self.inf["n_iguales"], self.inf["n_faltan"]), (2, 1, 3))
        faltan = {Path(x["json"]).stem: x["porque"] for x in self.inf["faltan"]}
        self.assertEqual(faltan["ROXs12b_libre_avprimaria_avfija1.8_s1"], "0 gemelas")
        self.assertEqual(faltan["ROXs12b_libre_avprimaria_avfija2.5_s1"], "2 gemelas")
        self.assertIn("nlive", faltan["ROXs12b_libre_avprimaria_avfija3_s1"])
        self.assertTrue((self.salida / "cadenas_con_peso.json").exists())

    def test_la_gemela_entra_con_el_nombre_de_la_original(self):
        f = self.dest / self.orig["buena"].name
        d = json.loads(f.read_text())
        self.assertEqual(d["etiqueta"], PAPER["etiqueta"])
        self.assertTrue(d["banda_una_vez"])
        self.assertEqual(d["logz"], -2.0)
        self.assertEqual(d["_etiqueta_gemela"], "ROXs12b_libre_avprimaria_bandaunavez_s1")
        self.assertEqual(d["_gemela"], str(self.gem["buena"]))
        self.assertEqual(d["_gemela_de"], str(self.orig["buena"]))
        z = f.with_suffix(".npz")
        self.assertTrue(z.is_symlink())
        self.assertEqual(z.resolve(), self.gem["buena"].with_suffix(".npz").resolve())

    def test_la_etiqueta_vieja_se_empareja(self):
        d = json.loads((self.dest / self.orig["vieja"].name).read_text())
        self.assertTrue(d["banda_una_vez"])
        self.assertEqual(d["etiqueta"], "ROXs42Bb_libre_avprimaria_nlive500_s1")

    def test_lo_que_no_ve_el_ir_va_tal_cual(self):
        f = self.dest / self.orig["muse"].name
        self.assertEqual(f.read_text(), self.orig["muse"].read_text())
        self.assertEqual(f.with_suffix(".npz").resolve(), self.orig["muse"].with_suffix(".npz").resolve())

    def test_lo_que_falta_no_entra(self):
        for k in ("sin_gemela", "otra_config", "dos_gemelas"):
            self.assertFalse((self.dest / self.orig[k].name).exists(), k)

    def test_no_pisa_una_salida(self):
        with self.assertRaises(SystemExit):
            self.cp.arma([self.base / "orig"], [self.base / "lote"], self.salida, base=self.base)

    def test_los_scripts_la_leen_por_la_etiqueta_de_la_original(self):
        K = self.tc.Cadenas([self.salida])
        (d,) = K.exige([PAPER["etiqueta"]])
        self.assertTrue(d["banda_una_vez"])
        self.assertEqual(K.forma(), carga_script("teff_bayes").CON_PESO)

    def test_mezclar_las_dos_formas_se_para(self):
        """Con la carpeta de siempre detrás, la cadena sin gemela se rellenaría con la de sin peso: `exige` se para."""
        K = self.tc.Cadenas([self.salida, self.base / "orig"])
        K.exige([PAPER["etiqueta"]])
        with self.assertRaises(SystemExit):
            K.exige(["ROXs12b_libre_avprimaria_avfija1.8_s1"])


if __name__ == "__main__":
    unittest.main()
