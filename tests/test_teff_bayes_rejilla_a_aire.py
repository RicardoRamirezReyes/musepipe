"""`scripts/teff_bayes.py --rejilla-a-aire` (2026-11-09): una rejilla en vacío (DRIFT-PHOENIX, Sonora Diamondback)
llevada al aire en los dos brazos antes de degradarla, como MUSE (`docs/2026-11-09_rejillas_en_vacio.md`).

Lo que se prueba son invariantes, no cifras del run: sin la opción todo es lo de siempre (la etiqueta, el json, el
`Modelo`, lo que `modelo_de_cadena` le pasa); con una rejilla en aire o sin marco medido falla antes de leer nada; la
conversión es la de `musepipe.models.airvac` y no toca los modelos de entrada; la corrida es una variante. Con los
datos de /mnt/2TB: el marco que declara `MARCO_REJILLA` es el que tienen los npz (núcleos de K I en las rejillas de paso
fino), y con la opción cambian el modelo y nada más (los parámetros y los datos son los mismos).
"""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from tests._datos import IR_DATA, carga_script, modelo_teff, requiere, runs_del_paper

#: un json de cadena del paper, con las claves que llevan (las de `tests/test_teff_bayes_variantes.py`)
PAPER = dict(etiqueta="ROXs42Bb_drift_libre_avprimaria_s1", slug="ROXs42Bb", run="ROXs42Bb_realigned", modo="libre",
             av="primaria", av_fija=None, rejilla="drift", datos="todo", r_analisis=500, nodos_interpolados=[],
             ejes={}, tracks=None, nlive=800, semilla=1, ndim=12, nombres=[], segundos=1.0, ncall=1, logz=-1.0,
             logz_err=0.1, logl_max=-1.0, chi2nu_mejor={}, chi2nu_mejor_inflado={}, mejor={}, verdad=None,
             posterior={}, n_puntos={})


class ValidaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_cada_rejilla_declara_su_marco(self):
        self.assertEqual(set(self.tb.MARCO_REJILLA), set(self.tb.REJILLAS))
        self.assertLessEqual(set(self.tb.MARCO_REJILLA.values()), {"air", "vacuum", None})

    def test_sin_la_opcion_no_falla_nada(self):
        for r in self.tb.REJILLAS:
            self.tb.valida_rejilla_a_aire(False, r)

    def test_solo_las_rejillas_en_vacio(self):
        for r, marco in self.tb.MARCO_REJILLA.items():
            with self.subTest(r):
                if marco == "vacuum":
                    self.tb.valida_rejilla_a_aire(True, r)
                else:
                    with self.assertRaises(ValueError):
                        self.tb.valida_rejilla_a_aire(True, r)
        self.assertEqual(self.tb.MARCO_REJILLA["drift"], "vacuum")
        self.assertEqual(self.tb.MARCO_REJILLA["diamondback1600_f2"], "vacuum")
        self.assertEqual(self.tb.MARCO_REJILLA["btsettl"], "air")

    def test_modelo_falla_antes_de_leer_nada(self):
        # un slug que no existe: si validara después de leer, el error sería otro
        with self.assertRaises(ValueError):
            self.tb.Modelo("no_existe", rejilla="btsettl", rejilla_a_aire=True)

    def test_un_modelo_de_new_no_convierte(self):
        self.assertFalse(self.tb.Modelo.__new__(self.tb.Modelo).rejilla_a_aire)


class ConvierteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_los_dos_brazos_de_vacio_a_aire_sin_tocar_la_entrada(self):
        from musepipe.models.airvac import air_to_vacuum, vacuum_to_air
        aire = np.array([7664.899, 8183.256, 12432.27, 22935.0])
        vac = air_to_vacuum(aire)
        pls = [dict(vis=(vac[:2], np.ones(2)), nir=(vac[2:], np.full(2, 2.0)), teff=2200.0)]
        (t,) = self.tb.rejilla_a_aire(pls)
        np.testing.assert_allclose(t["vis"][0], aire[:2], rtol=0, atol=1e-6)
        np.testing.assert_allclose(t["nir"][0], aire[2:], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(t["nir"][0], vacuum_to_air(vac[2:]))
        np.testing.assert_array_equal(t["nir"][1], pls[0]["nir"][1])
        self.assertEqual(t["teff"], 2200.0)
        np.testing.assert_array_equal(pls[0]["vis"][0], vac[:2])   # la entrada no cambia


class EtiquetaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def _a(self, **kw):
        base = dict(etiqueta=None, slug="ROXs42Bb", rejilla="diamondback1600_f1", modo="libre", tracks="ATMO2020",
                    av="primaria", plantilla=None, av_fija=1.8, inyecta_bt=None, datos="todo", r250=False,
                    semilla=1)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_sin_la_opcion_la_de_siempre(self):
        for a in (self._a(), self._a(rejilla_a_aire=False)):
            self.assertEqual(self.tb.etiqueta_de(a), "ROXs42Bb_diamondback1600_f1_libre_avprimaria_avfija1.8_s1")

    def test_la_pieza_va_detras_del_peso(self):
        self.assertEqual(self.tb.etiqueta_de(self._a(rejilla_a_aire=True)),
                         "ROXs42Bb_diamondback1600_f1_libre_avprimaria_avfija1.8_aire_s1")
        self.assertEqual(self.tb.etiqueta_de(self._a(rejilla_a_aire=True, banda_una_vez=True)),
                         "ROXs42Bb_diamondback1600_f1_libre_avprimaria_avfija1.8_bandaunavez_aire_s1")


class VarianteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_la_llevada_a_aire_es_la_del_paper(self):
        """Regla por rejilla (autor, 2026-11-26; asserts invertidos y test renombrado con su «sí» del 2026-12-10;
        antes `test_es_variante_y_no_entra_en_las_tablas`): en una rejilla en vacío, como la DRIFT de `PAPER`, la
        cadena del paper es la llevada a aire (`teff_bayes.valor_paper`); la que no lo está, lleve o no la clave, es
        la variante y no entra en las tablas."""
        d = {**PAPER, "rejilla_a_aire": True}
        self.assertFalse(self.tb._es_variante(d))
        self.assertTrue(self.tb._de_la_tabla(d))
        self.assertTrue(self.tb._de_rejillas(d))
        self.assertTrue(self.tb._es_variante(PAPER))
        self.assertIs(self.tb.VARIANTES_JSON["rejilla_a_aire"], False)
        # en vacío, el False escrito explícitamente es lo mismo que no llevar la clave: una variante
        self.assertTrue(self.tb._es_variante({**PAPER, "rejilla_a_aire": False}))


class ReconstruyeTests(unittest.TestCase):
    """`modelo_de_cadena` le pasa al `Modelo` lo que dice el json (con un `Modelo` de mentira que lo apunta)."""

    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def test_lee_rejilla_a_aire_solo_si_esta(self):
        visto = {}

        class Falso:
            nombres = ["teff"]

            def __init__(self, *args, **kw):
                visto.clear()
                visto.update(kw)

        with mock.patch.object(self.tb, "Modelo", Falso):
            self.tb.modelo_de_cadena({**PAPER, "mejor": {"teff": 2600.0}})
            self.assertNotIn("rejilla_a_aire", visto)   # las cadenas de siempre, con los argumentos de siempre
            self.tb.modelo_de_cadena({**PAPER, "mejor": {"teff": 2600.0}, "rejilla_a_aire": True})
            self.assertIs(visto["rejilla_a_aire"], True)


class _ModeloFalso:
    """Lo que `ajusta` lee de un `Modelo`, sin datos; apunta los argumentos por nombre."""
    visto = {}

    def __init__(self, *args, **kw):
        type(self).visto = dict(kw)
        self.run, self.r_analisis, self.rellenados, self.degrada = "RUN", 500, [], None
        self.rk_fijo, self.td_rango = None, None
        self.T0, self.dT, self.nT, self.G0, self.dG, self.nG = 2000.0, 100.0, 11, 3.0, 0.5, 7
        self.nombres, self.ndim = ["teff", "logg", "av"], 3
        self.dir_rejilla = Path("/rejilla")
        self.segs = [dict(nombre="OSIRIS_K", d=np.zeros(84))]

    def chi2(self, th, inflado=False):
        return {"OSIRIS_K": 1.0}


def _corre_falso(mod, nlive, semilla):
    m = np.ones((10, mod.ndim))
    return dict(segundos=0.0, ncall=1, logz=-1.0, logz_err=0.1, muestras=m, derivadas=np.ones((10, 5)),
                mejor=m[0], logl_max=-1.0)


class AjustaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")

    def _json(self, *opciones):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(self.tb, "Modelo", _ModeloFalso), \
                mock.patch.object(self.tb, "corre", _corre_falso):
            self.tb.main(["ajusta", "ROXs42Bb", "--rejilla", "drift", "--salida", t, *opciones])
            (f,) = Path(t).glob("*.json")
            return json.loads(f.read_text())

    def test_sin_la_opcion_ni_clave_ni_argumento(self):
        d = self._json()
        self.assertNotIn("rejilla_a_aire", d)
        self.assertNotIn("rejilla_a_aire", _ModeloFalso.visto)
        self.assertTrue(self.tb._es_variante(d))      # DRIFT en vacío sin llevar a aire: variante (regla del 26-11)

    def test_con_la_opcion_clave_etiqueta_y_argumento(self):
        d = self._json("--rejilla-a-aire")
        self.assertIs(d["rejilla_a_aire"], True)
        self.assertEqual(d["etiqueta"], "ROXs42Bb_drift_libre_avprimaria_aire_s0")
        self.assertIs(_ModeloFalso.visto["rejilla_a_aire"], True)
        self.assertFalse(self.tb._es_variante(d))     # DRIFT llevada a aire: la cadena del paper (regla del 26-11)
        self.assertLessEqual(set(d), self.tb.CLAVES_JSON | set(self.tb.VARIANTES_JSON))


# ------------------------------------------------------------------ datos reales
#: K I (NIST, aire): el doblete del óptico y los dos pares de J
KI_AIRE_A = (7664.899, 7698.965, 11690.21, 11772.83, 12432.27, 12522.12)


def _nucleo(w, f, centro, medio=2.5):
    """λ del mínimo de una línea (parábola en los 7 puntos del mínimo) en ±`medio` Å, o None si no es un pozo."""
    sel = (w > centro - medio) & (w < centro + medio)
    ww, ff = w[sel], f[sel]
    if ww.size < 20:
        return None
    i = int(np.argmin(ff))
    if i < 4 or i > ff.size - 5:
        return None
    a, b, _ = np.polyfit(ww[i - 3:i + 4] - ww[i], ff[i - 3:i + 4], 2)
    return float(ww[i] - b / (2 * a)) if a > 0 else None


@pytest.mark.external_data
@requiere("ir")
class MarcoMedidoTests(unittest.TestCase):
    """El marco que declara `MARCO_REJILLA` es el de los npz, en las rejillas de paso fino (≤ 0.2 Å): los núcleos de
    K I caen en su λ de aire (aire) o de vacío (vacío), a menos de 0.3 Å (aire–vacío: 2.1–3.4 Å)."""

    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")
        cls.tp = carga_script("tipo_ir_plantillas")

    def test_los_nucleos_de_k_i_dicen_el_marco_declarado(self):
        from musepipe.models.airvac import air_to_vacuum
        vistos = 0
        for rej, nodo in (("btsettl", "teff2400_logg4.0.npz"), ("bt_dusty", "teff2600_logg3.5.npz"),
                          ("diamondback1600_f2", "teff2200_logg3.5.npz")):
            p = self.tb.REJILLAS[rej]["dir"] / nodo
            if not p.exists():
                continue
            w, f, _ = self.tp._npz(p)
            marco = self.tb.MARCO_REJILLA[rej]
            for l_aire in KI_AIRE_A:
                esperado = l_aire if marco == "air" else float(air_to_vacuum(l_aire))
                x0 = _nucleo(w, f, esperado)
                with self.subTest(rejilla=rej, linea=l_aire):
                    self.assertIsNotNone(x0)
                    self.assertLess(abs(x0 - esperado), 0.3)
                vistos += 1
        if not vistos:
            raise unittest.SkipTest(f"sin los npz de las rejillas en {IR_DATA}")


@pytest.mark.external_data
@pytest.mark.slow
@requiere("runs", "ir")
class ModeloDatosTests(unittest.TestCase):
    """Con Diamondback de /mnt/2TB y una plantilla como dato: con la opción cambia el modelo y nada más."""

    @classmethod
    def setUpClass(cls):
        cls.tb = carga_script("teff_bayes")
        if "ROXs42Bb" not in runs_del_paper():
            raise unittest.SkipTest("Diamondback solo cubre a ROXs 42B b (≤ 2400 K)")
        kw = dict(rejilla="diamondback1600_f2", plantilla="TWA26", semilla=1)
        try:
            cls.sin = modelo_teff("ROXs42Bb", **kw)
            cls.con = modelo_teff("ROXs42Bb", rejilla_a_aire=True, **kw)
        except (OSError, SystemExit) as exc:   # sin las rejillas de /mnt/2TB
            raise unittest.SkipTest(f"no se puede construir el modelo: {exc}")

    def _puntos(self, mod, n, semilla):
        rng = np.random.default_rng(semilla)
        return [mod.prior_transform(rng.uniform(0.05, 0.95, mod.ndim)) for _ in range(n)]

    def test_los_parametros_y_los_datos_son_los_mismos(self):
        self.assertEqual(self.con.nombres, self.sin.nombres)
        for s, c in zip(self.sin.segs, self.con.segs):
            for k in ("w", "d", "e2"):
                np.testing.assert_array_equal(c[k], s[k], err_msg=f"{s['nombre']} {k}")

    def test_cambia_el_modelo_en_los_dos_brazos(self):
        cambia = set()
        for th in self._puntos(self.con, 3, 0):
            for s, mc, ms in zip(self.con.segs, self.con.modelos(th), self.sin.modelos(th)):
                ok = np.isfinite(mc) & np.isfinite(ms)
                if np.any(mc[ok] != ms[ok]):
                    cambia.add("vis" if s["banda"] == "vis" else "nir")
            self.assertNotEqual(self.con.loglike(th), self.sin.loglike(th))
        self.assertEqual(cambia, {"vis", "nir"})


if __name__ == "__main__":
    unittest.main()
