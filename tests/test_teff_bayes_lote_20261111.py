"""Las tres opciones de `teff_bayes` del 2026-11-11: `solo_pares`, `polvo_en_muse` y `estrella`.

`ReglasTests` no lee nada del proyecto: las combinaciones que se rechazan, las piezas de la etiqueta, las claves
de `VARIANTES_JSON` y `_solo_pares` sobre un segmento inventado. `DatosRealesTests` (marcas `external_data` y
`slow`) arma el modelo de ROXs 12 b y de ROXs 42B b con los datos del paper y comprueba invariantes: los píxeles
de `solo_pares` son los de los pares de R = 250, y `polvo_en_muse` cambia el modelo de MUSE y deja igual el del IR.
"""
import argparse
import unittest

import numpy as np
import pytest

from _datos import carga_script, raiz_proyecto, raiz_temporal, requiere

tb = carga_script("teff_bayes")


def _args(**kw):
    base = dict(etiqueta=None, slug="X", rejilla="btsettl", modo="libre", tracks="ATMO2020", av="primaria",
                plantilla=None, av_fija=None, inyecta_bt=None, datos="todo", r250=False, semilla=1)
    return argparse.Namespace(**{**base, **kw})


class ReglasTests(unittest.TestCase):
    def test_combinaciones_rechazadas(self):
        v = tb.valida_lote_20261111
        v()                                                     # sin opciones, nada que rechazar
        v(solo_pares=True)
        v(polvo_en_muse=True)
        v(polvo_en_muse=True, rk_fijo=0.5)
        v(estrella=True, datos="muse")
        for kw in (dict(solo_pares=True, r250=True), dict(solo_pares=True, muse_nativo=True),
                   dict(polvo_en_muse=True, datos="muse"), dict(polvo_en_muse=True, datos="ir"),
                   dict(polvo_en_muse=True, rk_fijo=0.0), dict(estrella=True), dict(estrella=True, datos="ir"),
                   dict(estrella=True, datos="muse", plantilla="TWA26"),
                   dict(estrella=True, datos="muse", inyecta_bt=(2500.0, 4.0, 1.8, 2.0))):
            with self.assertRaises(ValueError, msg=kw):
                v(**kw)

    def test_etiqueta_y_claves(self):
        self.assertEqual(tb.etiqueta_de(_args()), "X_libre_avprimaria_s1")       # sin opciones, la de siempre
        self.assertEqual(tb.etiqueta_de(_args(banda_una_vez=True, solo_pares=True)),
                         "X_libre_avprimaria_bandaunavez_solopares_s1")
        self.assertEqual(tb.etiqueta_de(_args(banda_una_vez=True, polvo_en_muse=True, av_fija=1.8)),
                         "X_libre_avprimaria_avfija1.8_bandaunavez_polvomuse_s1")
        self.assertEqual(tb.etiqueta_de(_args(rejilla="btsettl_caliente", datos="muse", estrella=True)),
                         "X_btsettl_caliente_libre_avprimaria_solomuse_estrella_s1")
        for k in ("solo_pares", "estrella"):
            self.assertIs(tb.VARIANTES_JSON[k], False)
            self.assertIs(getattr(tb.Modelo, k), False)                           # el valor por defecto de la clase
            self.assertTrue(tb._es_variante({"modo": "libre", "av": "primaria", k: True}), k)
        # polvo_en_muse: forma del paper (autor, 2026-11-14, «Sí, en todos»; cambio de este test autorizado por él)
        self.assertNotIn("polvo_en_muse", tb.VARIANTES_JSON)
        self.assertIn("polvo_en_muse", tb.CLAVES_JSON)
        self.assertIs(tb.Modelo.polvo_en_muse, False)
        self.assertFalse(tb._es_variante({"modo": "libre", "av": "primaria", "polvo_en_muse": True}))
        self.assertIn("btsettl_caliente", tb.REJILLAS)
        self.assertLess(tb.R_ESTRELLA_RJ[0], tb.R_ESTRELLA_RJ[1])

    def test_solo_pares(self):
        # ocho píxeles de 15 Å: 0–3 contiguos, un hueco, 4–7 contiguos; el píxel 5 es malo
        lo = np.array([0, 15, 30, 45, 100, 115, 130, 145], float)
        s = dict(w=lo + 7.5, lo=lo, hi=lo + 15, f=np.ones(8), e=np.ones(8),
                 bueno=np.array([1, 1, 1, 1, 1, 0, 1, 1], bool))
        t = tb._solo_pares(s)
        self.assertEqual(t["bueno"].tolist(), [True, True, True, True, False, False, True, True])
        np.testing.assert_array_equal(t["w"], s["w"])                # no agrupa: los píxeles son los mismos
        par = tb._empareja(s)                                         # los pares que R = 250 daría por buenos
        np.testing.assert_allclose(par["w"][par["bueno"]], t["w"][t["bueno"]].reshape(-1, 2).mean(1))
        # un número impar de píxeles: el último no tiene pareja
        u = tb._solo_pares({k: v[:7] for k, v in s.items()})
        self.assertEqual(u["bueno"].tolist(), [True, True, True, True, False, False, False])


@pytest.mark.external_data
@pytest.mark.slow
@requiere("runs", "ir")
class DatosRealesTests(unittest.TestCase):
    def test_solo_pares_son_los_pares_de_r250(self):
        with raiz_temporal(raiz_proyecto()):
            pares = tb.Modelo("ROXs12b", banda_una_vez=True, solo_pares=True)
            r250 = tb.Modelo("ROXs12b", banda_una_vez=True, r250=True)
        self.assertEqual(pares.nombres, r250.nombres)
        for a, b in zip(r250.segs, pares.segs):
            self.assertEqual(len(b["w"]), 2 * len(a["w"]), a["nombre"])
            np.testing.assert_allclose(b["w"].reshape(-1, 2).mean(1), a["w"])

    def test_polvo_en_muse_solo_cambia_muse(self):
        with raiz_temporal(raiz_proyecto()):
            sin = tb.Modelo("ROXs42Bb", banda_una_vez=True)
            con = tb.Modelo("ROXs42Bb", banda_una_vez=True, polvo_en_muse=True)
        self.assertEqual(sin.nombres, con.nombres)
        th = sin.prior_transform(np.full(sin.ndim, 0.5))
        for s, a, b in zip(sin.segs, sin.modelos(th), con.modelos(th)):
            if s["banda"] == "vis":
                self.assertTrue(np.all(b > a), s["nombre"])           # el polvo suma flujo en MUSE (r_K > 0)
            else:
                np.testing.assert_array_equal(a, b)
        th0 = th.copy()
        th0[sin.pos["rk"]] = 0.0                                      # sin polvo, los dos modelos son el mismo
        for a, b in zip(sin.modelos(th0), con.modelos(th0)):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
