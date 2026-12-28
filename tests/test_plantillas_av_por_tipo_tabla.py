"""La tabla de la extinción de cada plantilla por tipo espectral (`scripts/plantillas_av_por_tipo.py`).

`TablaTests` trabaja con un resultado inventado, sin leer nada del proyecto: las filas en LaTeX (negrita en el mejor
subtipo de cada biblioteca, «≥» en el extremo del eje de A_V, «--» donde un objeto no tiene el subtipo) y su
comparación con un tex. `DatosRealesTests` (marcas `external_data` y `slow`) repite el ajuste sobre los runs del
paper: el script solo da cifras si reproduce el producto de G3, así que basta con que termine, y se comprueban
invariantes (un solo mejor subtipo por biblioteca, con Δχ² = 0, y A_V dentro del eje).
"""
import unittest

import pytest

from _datos import carga_script, raiz_proyecto, requiere

pa = carga_script("plantillas_av_por_tipo")


def _fila(spt, code, av, dchi2, chi2_red):
    return dict(spt=spt, spt_code=code, object="X", av=av, chi2=100.0 + dchi2, dchi2=dchi2, chi2_red_25A=chi2_red,
                av_25A=av)


def _res():
    a = dict(filas=[_fila("M4", 4.0, 9.0, 900.0, 30.0), _fila("M7", 7.0, 4.1, 86.4, 4.06),
                    _fila("M8", 8.0, 3.3, 0.0, 2.96)], av_eje=[0.0, 10.0])
    b = dict(filas=[_fila("M7", 7.0, 5.0, 1189.0, 14.9), _fila("M9", 9.0, 2.5, 0.0, 4.49)], av_eje=[0.0, 5.0])
    return {"A": dict(nombre="A", run="a", bibliotecas={"templates_young": a}),
            "B": dict(nombre="B", run="b", bibliotecas={"templates_young": b})}


def _tex(bloques):
    cuerpo = "".join(f"\\multicolumn{{7}}{{l}}{{{t}}} \\\\\n" + "\n".join(f) + "\n\\hline\n" for t, f in bloques)
    return ("\\begin{table}\n\\label{tab:templates_av}\n\\begin{tabular}{l c c c c c c}\n\\hline\\hline\n"
            "Type & a & b & c & d & e & f \\\\\n\\hline\n" + cuerpo + "\\end{tabular}")


class TablaTests(unittest.TestCase):
    def test_filas(self):
        bloques = pa.filas_tex(_res(), 5.0)
        self.assertEqual([t for t, _ in bloques], ["Young"])          # solo las bibliotecas con filas
        filas = bloques[0][1]
        self.assertEqual([f.split(" & ")[0] for f in filas], ["M7", "M8", "M9"])   # desde M5; la unión de los dos
        self.assertEqual(filas[0], "M7 & 4.1 & 86 & 4.06 & \\(\\ge\\)5.0 & 1189 & 14.90 \\\\")
        self.assertEqual(filas[1], "M8 & \\textbf{3.3} & \\textbf{0} & \\textbf{2.96} & -- & -- & -- \\\\")
        self.assertEqual(filas[2], "M9 & -- & -- & -- & \\textbf{2.5} & \\textbf{0} & \\textbf{4.49} \\\\")

    def test_tex(self):
        res = _res()
        bloques = pa.filas_tex(res, 5.0)
        tex = _tex(bloques)
        self.assertEqual(pa.compara_tex(tex, res, 5.0), [])
        for viejo, nuevo in (("4.1 & 86", "4.2 & 86"),                               # una cifra
                             ("\\textbf{3.3}", "3.3"),                               # una negrita de menos
                             ("\\(\\ge\\)5.0", "5.0")):                              # un «≥» de menos
            self.assertEqual(len(pa.compara_tex(tex.replace(viejo, nuevo), res, 5.0)), 1, viejo)
        self.assertEqual(len(pa.compara_tex(_tex(bloques + bloques), res, 5.0)), 1)   # un bloque de más
        self.assertEqual(len(pa.compara_tex(_tex([(bloques[0][0], bloques[0][1][:-1])]), res, 5.0)), 1)
        self.assertEqual(pa.compara_tex("sin tabla", res, 5.0), ["no hay \\label{tab:templates_av} en el tex"])


@pytest.mark.external_data
@pytest.mark.slow
@requiere("runs", "bibliotecas")
class DatosRealesTests(unittest.TestCase):
    def test_reproduce_el_producto(self):
        raiz = raiz_proyecto()
        for slug, (run, _) in pa.runs_del_paper(pa.ROOT).items():
            bibs = pa.ajusta_run(run, raiz)           # para con SystemExit si no reproduce el producto de G3
            for nombre, b in bibs.items():
                mejores = [f for f in b["filas"] if f["dchi2"] == 0.0]
                self.assertEqual(len(mejores), 1, (slug, nombre))
                self.assertEqual(mejores[0]["spt"], b["mejor"])
                self.assertTrue(all(f["dchi2"] >= 0 and b["av_eje"][0] <= f["av"] <= b["av_eje"][1]
                                    for f in b["filas"]), (slug, nombre))


if __name__ == "__main__":
    unittest.main()
