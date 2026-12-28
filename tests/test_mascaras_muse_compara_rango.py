"""La Tabla D.2 con el rango con signo de cada cambio (`scripts/mascaras_muse_compara.py`, forma del 2026-11-11).

Cadenas sintéticas (las de `test_mascaras_muse_compara._cadena`), sin leer nada del proyecto. Comprueba invariantes:
el rango contiene al máximo |cambio| de la forma anterior, las filas en LaTeX (`filas_tex`, un bloque por objeto)
pasan la comparación con el tex (`compara_tex`) y una cifra cambiada, un bloque de más o un rango donde va un solo
valor se detectan. La forma anterior (un bloque, máximos) la cubre `test_mascaras_muse_compara.test_filas_y_tex`.
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def _base():
    """El módulo del test de la forma anterior: trae `_cadena`, `ENTRADA` y el script ya cargado (`mc`)."""
    nombre = "test_mascaras_muse_compara"
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, AQUI / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


base = _base()
mc = base.mc
SLUGS = ["A", "B"]
CABECERA = ("\\begin{table*}\n\\label{tab:masks}\n\\begin{tabular}{l c c c c c c}\n\\hline\\hline\n"
            "Masks & Bins & Fits & a & b & c & d \\\\\n\\hline\n")


def _tex(bloques):
    return CABECERA + "".join(f"\\multicolumn{{7}}{{l}}{{{s}}} \\\\\n" + "\n".join(filas) + "\n\\hline\n"
                              for s, filas in bloques) + "\\end{tabular}"


class RangosTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        raiz = Path(self.tmp.name)
        ref, var = raiz / "ref", raiz / "var"
        ref.mkdir()
        var.mkdir()
        for slug, t0 in (("A", 2700.0), ("B", 2200.0)):
            for rejilla in ("btsettl", "drift"):
                base._cadena(ref, slug, rejilla=rejilla, teff=t0, logg=4.5, av=3.0)
            for k, (mascara, ventanas) in enumerate(mc.ORDEN):
                m = None if mascara == "paper" else mascara
                # BT-Settl baja T_eff y A_V, DRIFT los sube: el rango cruza el cero. En la primera fila log g no cambia.
                base._cadena(var, slug, mascara=m, ventanas=ventanas, teff=t0 - 10.0 * (k + 1), logg=4.5 - 0.1 * k,
                             av=3.0 - 0.05 * (k + 1), bins=90 + k)
                base._cadena(var, slug, rejilla="drift", mascara=m, ventanas=ventanas, teff=t0 + 5.0 * (k + 1),
                             logg=4.5 + 0.02 * k, av=3.0 + 0.1 * (k + 1), bins=90 + k)
        res = mc.calcula(mc.carga([ref]), mc.carga([var]), {s: base.ENTRADA for s in SLUGS})
        self.assertEqual(res["sin_pareja"], [])
        self.filas = mc.filas_tabla(res, SLUGS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_el_rango_contiene_al_maximo(self):
        """Menor ≤ mayor, y el mayor de sus valores absolutos es el máximo |cambio| de la forma anterior."""
        for k, f in enumerate(self.filas):
            self.assertIsNotNone(f, k)
            self.assertEqual(len(f["rangos"]), len(f["cambios"]))
            for c, (lo, hi) in zip(f["cambios"], f["rangos"]):
                self.assertLessEqual(lo, hi)
                self.assertAlmostEqual(max(abs(lo), abs(hi)), c, places=9)
            for b in range(len(SLUGS)):   # T_eff: de −10 (k + 1) a +5 (k + 1) K en los dos objetos
                self.assertEqual(f["rangos"][4 * b], [-10.0 * (k + 1), 5.0 * (k + 1)])
        self.assertEqual(self.filas[0]["rangos"][1], [0.0, 0.0])   # log g sin cambio: rango de un solo valor

    def test_celdas(self):
        self.assertEqual(mc.rango_tex([-48.0, 3.0], 0), "\\(-48\\) to \\(+3\\)")
        self.assertEqual(mc.rango_tex([2.0, 2.0], 0), "\\(+2\\)")
        self.assertEqual(mc.rango_tex([-0.004, 0.012], 2), "\\(0.00\\) to \\(+0.01\\)")   # el cero, sin signo
        self.assertEqual(mc.rango_tex([-0.001, 0.002], 2), "\\(0.00\\)")
        self.assertEqual(mc.rango_tex(None, 2), "--")

    def test_tex_por_bloques(self):
        """Las filas de `filas_tex` pasan la comparación; una cifra cambiada, un bloque de más o un rango donde va un
        solo valor se detectan, y se dice en qué bloque."""
        bloques = mc.filas_tex(self.filas, SLUGS)
        self.assertEqual([s for s, _ in bloques], SLUGS)
        self.assertTrue(all(len(filas) == len(mc.ORDEN) for _, filas in bloques))
        tex = _tex(bloques)
        self.assertEqual(mc.compara_tex(tex, self.filas), [])
        # el extremo superior de T_eff de la segunda fila del segundo objeto: +10 → +11
        fila = bloques[1][1][1]
        self.assertIn("\\(-20\\) to \\(+10\\)", fila)
        mal = _tex([bloques[0], ("B", bloques[1][1][:1] + [fila.replace("to \\(+10\\)", "to \\(+11\\)")]
                                 + bloques[1][1][2:])])
        dif = mc.compara_tex(mal, self.filas)
        self.assertEqual(len(dif), 1)
        self.assertIn("bloque 2, fila 2", dif[0])
        # un rango donde los dos extremos son iguales (log g de la primera fila) no pasa
        primera = bloques[0][1][0]
        self.assertIn("& \\(0.00\\) &", primera)
        mal = _tex([("A", [primera.replace("& \\(0.00\\) &", "& \\(0.00\\) to \\(+0.01\\) &", 1)] + bloques[0][1][1:]),
                    bloques[1]])
        self.assertEqual(len(mc.compara_tex(mal, self.filas)), 1)
        # tres bloques para dos objetos
        dif = mc.compara_tex(_tex(bloques + [bloques[0]]), self.filas)
        self.assertEqual(len(dif), 1)
        self.assertIn("3 bloques", dif[0])
        # una fila con una celda de menos
        corta = " & ".join(primera.rstrip("\\ ").split(" & ")[:-1]) + " \\\\"
        dif = mc.compara_tex(_tex([("A", [corta] + bloques[0][1][1:]), bloques[1]]), self.filas)
        self.assertTrue(any("celdas" in x for x in dif))


if __name__ == "__main__":
    unittest.main()
