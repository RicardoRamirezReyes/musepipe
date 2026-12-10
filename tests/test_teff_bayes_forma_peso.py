"""`scripts/teff_bayes.py`: la forma del peso por banda de un conjunto de cadenas (`forma_peso`, 2026-11-05).

Desde la decisión 5 del autor (2026-11-05), el peso por banda (`--banda-una-vez`) es la forma de referencia del paper
y la forma sin peso se da también. `banda_una_vez` ya no es una variante: la forma la da el conjunto de cadenas que se
le pasa a cada script, y `forma_peso` se para si un conjunto mezcla las dos. Se prueban invariantes, sin datos: qué
cadenas cuenta (solo las que ven el IR), qué devuelve y que se para al mezclar; y que las tablas del paper (`filas_tabla`,
`filas_rejillas`) se paran también.
"""
import unittest

from tests._datos import carga_script

#: un json de cadena del paper, con las claves que llevan (las de `tests/test_teff_bayes_variantes.py`)
PAPER = dict(etiqueta="ROXs12b_libre_avprimaria_s1", slug="ROXs12b", run="ROXs12b_invvar", modo="libre",
             av="primaria", av_fija=None, rejilla="btsettl", datos="todo", r_analisis=500, nodos_interpolados=[],
             ejes={}, tracks=None, nlive=500, semilla=1, ndim=12, nombres=[], segundos=1.0, ncall=1, logz=-1.0,
             logz_err=0.1, logl_max=-1.0, chi2nu_mejor={}, chi2nu_mejor_inflado={}, mejor={}, verdad=None,
             posterior={}, n_puntos={})


def _con(**k):
    return {**PAPER, "banda_una_vez": True, **k}


def _sin(**k):
    return {**PAPER, **k}


class FormaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_le_cambia_el_peso_solo_si_ve_el_ir(self):
        self.assertTrue(self.tb.le_cambia_el_peso(_sin()))
        self.assertTrue(self.tb.le_cambia_el_peso(_sin(datos="ir")))
        self.assertTrue(self.tb.le_cambia_el_peso(_sin(modo="evo", tracks="ATMO2020")))
        self.assertFalse(self.tb.le_cambia_el_peso(_sin(datos="muse")))
        self.assertFalse(self.tb.le_cambia_el_peso(_sin(modo="evo_solo")))

    def test_las_dos_formas(self):
        self.assertEqual(self.tb.forma_peso([_con(), _con(datos="ir")]), self.tb.CON_PESO)
        self.assertEqual(self.tb.forma_peso([_sin(), _sin(datos="ir"), _sin(banda_una_vez=False)]), self.tb.SIN_PESO)

    def test_lo_que_no_ve_el_ir_no_cuenta(self):
        muse, evo_solo = _sin(datos="muse"), _sin(modo="evo_solo")
        self.assertEqual(self.tb.forma_peso([_con(), muse, evo_solo]), self.tb.CON_PESO)
        self.assertEqual(self.tb.forma_peso([_sin(), muse, evo_solo]), self.tb.SIN_PESO)
        self.assertIsNone(self.tb.forma_peso([muse, evo_solo]))
        self.assertIsNone(self.tb.forma_peso([]))

    def test_se_para_si_las_mezcla(self):
        with self.assertRaises(SystemExit) as cm:
            self.tb.forma_peso([_con(), _sin(etiqueta="ROXs12b_libre_avprimaria_avfija1.8_s1")], "prueba")
        self.assertIn("prueba", str(cm.exception))
        self.assertIn("ROXs12b_libre_avprimaria_avfija1.8_s1", str(cm.exception))

    def test_acepta_un_generador(self):
        self.assertEqual(self.tb.forma_peso(d for d in [_con()]), self.tb.CON_PESO)

    def test_las_tablas_del_paper_se_paran_si_las_mezclan(self):
        con, sin = _con(), _sin(av_fija=1.8, etiqueta="ROXs12b_libre_avprimaria_avfija1.8_s1")
        with self.assertRaises(SystemExit):
            self.tb.filas_tabla([con, sin], {}, {"ROXs12b": "ROXs~12~b"})
        with self.assertRaises(SystemExit):
            self.tb.filas_rejillas([con, sin], {}, {"ROXs12b": "ROXs~12~b"})


if __name__ == "__main__":
    unittest.main()
