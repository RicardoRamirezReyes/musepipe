"""La tabla del polvo en el espectro MUSE (`scripts/polvo_en_muse_compara.py`, apéndice D.14 del paper).

Sin leer nada del proyecto: las parejas se inventan y se comprueban las filas en LaTeX (nombre, «antes → después»,
Δ ln Z con signo, el cero sin signo), su orden y la comparación con un tex que las tiene igual y con uno que
difiere en una cifra, en el nombre de una fila o en el número de bloques.
"""
import unittest

from _datos import carga_script

pm = carga_script("polvo_en_muse_compara")


def _pareja(slug, rejilla, av_fija, sin, con, dlnz):
    claves = ("chi2nu_muse", "s_muse", "teff", "margen")
    return dict(slug=slug, rejilla=rejilla, av_fija=av_fija, sin=dict(zip(claves, sin)), con=dict(zip(claves, con)),
                dlnz=dlnz)


def _res():
    return dict(parejas=[_pareja("A", "btsettl", None, (12.94, 0.531, 2708.4, 0.142), (11.86, 0.557, 2697.6, 0.181), 4.04),
                         _pareja("B", "btsettl", None, (20.31, 1.499, 2172.2, -0.141), (3.74, 1.041, 2207.3, -0.118), 42.1),
                         _pareja("B", "btsettl", 2.5, (21.8, 1.38, 2302.0, -0.004), (5.2, 1.30, 2263.0, 0.1), 38.7),
                         _pareja("B", "drift", None, (52.6, 1.66, 2154.0, 0.06), (19.4, 1.31, 2162.0, 0.11), -0.04)],
                sin_pareja=[])


def _tex(bloques):
    cuerpo = "".join(f"\\multicolumn{{6}}{{l}}{{{s}}} \\\\\n" + "\n".join(f) + "\n\\hline\n" for s, f in bloques)
    return ("\\begin{table*}\n\\label{tab:dust_muse}\n\\begin{tabular}{l c c c c c}\n\\hline\\hline\n"
            "Fit & a & b & c & d & e \\\\\n\\hline\n" + cuerpo + "\\end{tabular}")


class TablaTests(unittest.TestCase):
    def test_filas(self):
        bloques = pm.filas_tex(_res())
        self.assertEqual([s for s, _ in bloques], ["A", "B"])
        self.assertEqual(bloques[0][1], ["\\quad BT-Settl, prior on \\(A_V\\) & \\(12.9 \\rightarrow 11.9\\) & "
                                         "\\(0.53 \\rightarrow 0.56\\) & \\(+4.0\\) & \\(2708 \\rightarrow 2698\\) & "
                                         "\\(+0.14 \\rightarrow +0.18\\) \\\\"])
        b = bloques[1][1]
        self.assertEqual(len(b), 3)
        self.assertTrue(b[1].startswith("\\quad BT-Settl, \\(A_V = 2.5\\) & "))
        self.assertIn("\\(0.00 \\rightarrow +0.10\\)", b[1])              # el cero, sin signo
        self.assertTrue(b[2].startswith("\\quad DRIFT-PHOENIX, prior on \\(A_V\\) & "))
        self.assertIn("& \\(0.0\\) &", b[2])                               # Δ ln Z que redondea a cero

    def test_tex(self):
        res = _res()
        bloques = pm.filas_tex(res)
        tex = _tex(bloques)
        self.assertEqual(pm.compara_tex(tex, res), [])
        for viejo, nuevo in (("20.3 \\rightarrow 3.7", "20.3 \\rightarrow 3.8"), ("\\(+42.1\\)", "\\(+42.2\\)"),
                             ("DRIFT-PHOENIX, prior", "BT-Settl, prior")):
            self.assertEqual(len(pm.compara_tex(tex.replace(viejo, nuevo, 1) if "BT-Settl, prior" not in nuevo
                                                else tex.replace(viejo, nuevo), res)), 1, viejo)
        self.assertEqual(len(pm.compara_tex(_tex(bloques + bloques[:1]), res)), 1)          # un bloque de más
        self.assertEqual(len(pm.compara_tex(_tex([bloques[0], (bloques[1][0], bloques[1][1][:-1])]), res)), 1)
        self.assertEqual(pm.compara_tex("sin tabla", res), ["no hay \\label{tab:dust_muse} en el tex"])


if __name__ == "__main__":
    unittest.main()
