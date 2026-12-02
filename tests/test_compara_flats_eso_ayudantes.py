"""`scripts/compara_flats_eso.py`: las piezas que deciden qué se compara, sin datos reales.

Lo que se vigila es lo que puede fallar en silencio:
  * la lectura de los crudos y las calibraciones de una cabecera de ESO: astropy expone las claves HIERARCH SIN el
    prefijo al recorrer la cabecera, y una expresión que lo exigía devolvía un conjunto vacío (le pasó a la primera
    versión de la comparación el 2026-12-02: "0 crudos en común" en vez de 11);
  * que la comparación PARE si nuestros crudos y los de ESO no son los mismos, salvo que se declare entrada distinta;
  * las estadísticas de la razón y la evaluación de las trazas (polinomio en la fila).
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from tests._datos import carga_script

cf = carga_script("compara_flats_eso")


def _cabecera(crudos=(), cal=(), params=()):
    h = fits.Header()
    for i, n in enumerate(crudos, 1):
        h[f"HIERARCH ESO PRO REC1 RAW{i} NAME"] = n
    for i, (catg, nombre) in enumerate(cal, 1):
        h[f"HIERARCH ESO PRO REC1 CAL{i} NAME"] = nombre
        h[f"HIERARCH ESO PRO REC1 CAL{i} CATG"] = catg
    for i, (nombre, valor) in enumerate(params, 1):
        h[f"HIERARCH ESO PRO REC1 PARAM{i} NAME"] = nombre
        h[f"HIERARCH ESO PRO REC1 PARAM{i} VALUE"] = valor
    return h


class LecturaDeCabeceras(unittest.TestCase):
    def test_crudos_cal_y_params(self):
        h = _cabecera(crudos=["MUSE.A.fits", "MUSE.B.fits"],
                      cal=[("MASTER_BIAS", "r.MUSE.A_tpl_0000.fits"), ("BADPIX_TABLE", "bp.fits")],
                      params=[("edgefrac", "0.5"), ("merge", "true")])
        self.assertEqual(cf._crudos(h), {"MUSE.A.fits", "MUSE.B.fits"})
        self.assertEqual(cf._cal(h), {"MASTER_BIAS": "r.MUSE.A_tpl_0000.fits", "BADPIX_TABLE": "bp.fits"})
        self.assertEqual(cf._params(h), {"edgefrac": "0.5", "merge": "true"})

    def test_cabecera_leida_de_un_fichero(self):
        # El caso real: la cabecera viene de disco, y las claves se recorren sin «HIERARCH».
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.fits"
            fits.PrimaryHDU(header=_cabecera(crudos=["MUSE.A.fits", "MUSE.B.fits"])).writeto(p)
            self.assertEqual(cf._crudos(fits.getheader(p, 0)), {"MUSE.A.fits", "MUSE.B.fits"})


class LecturaDelSof(unittest.TestCase):
    def test_solo_la_etiqueta_pedida(self):
        with tempfile.TemporaryDirectory() as d:
            noche = Path(d)
            (noche / "sof").mkdir()
            (noche / "sof" / "flat.sof").write_text(
                "/x/MUSE.A.fits FLAT\n/x/MUSE.B.fits FLAT\n/y/M.MUSE.bias.fits MASTER_BIAS\n\n")
            self.assertEqual(cf._sof(noche, "FLAT"), {"MUSE.A.fits": Path("/x/MUSE.A.fits"),
                                                      "MUSE.B.fits": Path("/x/MUSE.B.fits")})
            self.assertEqual(list(cf._sof(noche, "MASTER_BIAS")), ["M.MUSE.bias.fits"])


class Estadisticas(unittest.TestCase):
    def test_razon_identica(self):
        s = cf._estadisticas(np.ones(1000))
        self.assertEqual(s["mediana"], 1.0)
        self.assertEqual(s["sigma_robusta_rel"], 0.0)
        self.assertEqual(s["frac_gt_0.5pc"], 0.0)

    def test_fracciones(self):
        r = np.ones(1000)
        r[:10] = 1.02          # 1 % de los píxeles a +2 %: pasa del 0.5 % y del 1 %, no del 5 %
        s = cf._estadisticas(r)
        self.assertAlmostEqual(s["frac_gt_0.5pc"], 0.01)
        self.assertAlmostEqual(s["frac_gt_1pc"], 0.01)
        self.assertEqual(s["frac_gt_5pc"], 0.0)

    def test_vacio(self):
        self.assertEqual(cf._estadisticas(np.array([])), {"n": 0})


class Trazas(unittest.TestCase):
    def test_polinomio_en_la_fila(self):
        # x(y) = c0 + c1 y por slice: centro 100 + 0.01 y, bordes a ±40 px.
        cols = [fits.Column(name="SliceNo", format="J", array=np.array([1, 2]))]
        for j, c0 in enumerate((100.0, 60.0, 140.0)):
            for k in range(6):
                v = {0: c0, 1: 0.01}.get(k, 0.0)
                cols.append(fits.Column(name=f"tc{j}_{k:02d}", format="D", array=np.array([v, v + 200 * (k == 0)])))
        tabla = fits.BinTableHDU.from_columns(cols).data
        y = np.array([1.0, 2056.0, 4112.0])
        x = cf._traza(tabla, y)
        np.testing.assert_allclose(x["centro"][0], 100 + 0.01 * y)
        np.testing.assert_allclose(x["centro"][1], 300 + 0.01 * y)
        np.testing.assert_allclose(x["ancho"], 80.0)


class BusquedaDeLosFicherosDeEso(unittest.TestCase):
    CAT = [
        {"fichero": "M.MUSE.1.fits", "catg": "MASTER_FLAT", "crudos": {"A", "B"}},
        {"fichero": "M.MUSE.2.fits", "catg": "MASTER_FLAT", "crudos": {"C", "D"}},
        {"fichero": "M.MUSE.3.fits", "catg": "TRACE_TABLE", "crudos": {"A", "B"}},
    ]

    def test_exacta(self):
        self.assertEqual(cf._busca(self.CAT, "MASTER_FLAT", {"A", "B"})["fichero"], "M.MUSE.1.fits")
        self.assertEqual(cf._busca(self.CAT, "TRACE_TABLE", {"A", "B"})["fichero"], "M.MUSE.3.fits")

    def test_exacta_sin_coincidencia_para(self):
        # Un crudo de más (el flat viejo de 42B b: lámpara + crepúsculo) no es la misma entrada.
        with self.assertRaises(SystemExit):
            cf._busca(self.CAT, "MASTER_FLAT", {"A", "B", "X"})

    def test_entrada_distinta_toma_el_de_mas_crudos_en_comun(self):
        self.assertEqual(cf._busca(self.CAT, "MASTER_FLAT", {"A", "B", "X"}, exacta=False)["fichero"], "M.MUSE.1.fits")

    def test_entrada_distinta_ambigua_para(self):
        with self.assertRaises(SystemExit):
            cf._busca(self.CAT, "MASTER_FLAT", {"A", "C"}, exacta=False)

    def test_argumento_de_noche(self):
        self.assertEqual(cf._noche("/x/night_2022-08-28=night 28, lamp (Nov.)"),
                         (Path("/x/night_2022-08-28"), "night 28, lamp (Nov.)"))
        self.assertEqual(cf._noche("/x/night_2022-08-30"), (Path("/x/night_2022-08-30"), "night_2022-08-30"))

    def test_plan_lee_las_cabeceras(self):
        with tempfile.TemporaryDirectory() as d:
            eso = Path(d) / "eso"
            eso.mkdir()
            for nombre, catg, crudos in (("M.MUSE.f.fits", "MASTER_FLAT", ["A", "B"]),
                                         ("M.MUSE.t.fits", "TRACE_TABLE", ["A", "B"]),
                                         ("M.MUSE.b.fits", "MASTER_BIAS", ["A", "B"])):
                h = _cabecera(crudos=crudos)
                h["HIERARCH ESO PRO CATG"] = catg
                fits.PrimaryHDU(header=h).writeto(eso / nombre)
            noche = Path(d) / "night_2022-08-28"
            (noche / "sof").mkdir(parents=True)
            (noche / "sof" / "flat.sof").write_text("/r/A FLAT\n/r/B FLAT\n/r/bias.fits MASTER_BIAS\n")
            (c,) = cf.plan(eso, [f"{noche}=lamp"], [])
            self.assertEqual((c["eso_flat"], c["eso_traza"], c["etiqueta"], c["misma_entrada"]),
                             ("M.MUSE.f.fits", "M.MUSE.t.fits", "lamp", True))
            self.assertEqual(c["clave"], "01_2022-08-28")


class ParaSiLosCrudosNoCoinciden(unittest.TestCase):
    def _escena(self, d: Path, nuestros: list[str]):
        eso = d / "eso"
        eso.mkdir()
        fits.PrimaryHDU(header=_cabecera(crudos=["MUSE.A.fits", "MUSE.B.fits"])).writeto(eso / "flat.fits")
        fits.PrimaryHDU(header=_cabecera(crudos=["MUSE.A.fits", "MUSE.B.fits"])).writeto(eso / "traza.fits")
        noche = d / "noche"
        (noche / "sof").mkdir(parents=True)
        lineas = []
        for n in nuestros:
            h = fits.Header()
            h["HIERARCH ESO DPR TYPE"] = "FLAT,SKY" if n == "MUSE.C.fits" else "FLAT,LAMP"
            fits.PrimaryHDU(header=h).writeto(d / n)
            lineas.append(f"{d / n} FLAT")
        (noche / "sof" / "flat.sof").write_text("\n".join(lineas) + "\n")
        return eso, noche

    def test_misma_entrada_declarada_y_crudos_distintos_para(self):
        with tempfile.TemporaryDirectory() as d:
            eso, noche = self._escena(Path(d), ["MUSE.A.fits", "MUSE.C.fits"])
            c = dict(clave="prueba", etiqueta="prueba", nuestro=noche, eso_flat="flat.fits",
                     eso_traza="traza.fits", misma_entrada=True)
            with self.assertRaises(SystemExit) as e:
                cf.compara(eso, c)
            self.assertIn("NO son los mismos", str(e.exception))


if __name__ == "__main__":
    unittest.main()
