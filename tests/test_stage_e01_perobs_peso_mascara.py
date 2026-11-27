"""C1 por exposición: el peso `F_i` de cada exposición en la mezcla, con una fuente de campo dentro del radio.

`_flux_norm_table` mide `F(≤norm_radius)` de la estrella sobre el dato, fuera de la máscara del compañero y de la
fuente de campo. Lo que la máscara tapa depende del ancho de la PSF de cada exposición, así que sin corregirlo el
peso de cada una sale bajo en una fracción distinta y la mezcla queda mal pesada. En ROXs 42B (estrella de campo a
16.1 px, máscara de 12 px) la máscara tapaba el 4.6–18.6 % según la exposición, los pesos relativos se movían hasta
un 7.6 % y la corrección de apertura de la mezcla de 42B b un +0.3…+0.8 % (medido el 2026-11-25,
`~/muse_sesion_20261125/anillo_42bb/pesos_mezcla.py`). Aquí: dos exposiciones con el mismo flujo y PSF de anchos
distintos tienen que pesar igual.
"""

import unittest

import numpy as np

from musepipe.psf import evaluate_psf_model, source_mask, unmasked_psf_fraction
from musepipe.stages import stage_e01_perobs
from musepipe.stages.stage_e01_perobs import _flux_norm_table
from test_psf_mixture import moffat_doc

M = 61
CENTER = (30.0, 30.0)
FIELD = (30.0, 46.0)          # a 16 px, como en ROXs 42B
NORM = 25.0
FLUX = 1.0e5
WAVE = 7000.0


def _exposicion(fwhm):
    yy, xx = np.indices((M, M), dtype=np.float64)
    doc = moffat_doc(fwhm, norm_radius=NORM)
    psf = evaluate_psf_model(doc, WAVE, yy - CENTER[0], xx - CENTER[1])
    s = 1.2
    field = 1.0e4 * np.exp(-0.5 * ((yy - FIELD[0]) ** 2 + (xx - FIELD[1]) ** 2) / s ** 2) / (2 * np.pi * s * s)
    return doc, psf, FLUX * psf + field


class PesoConMascaraTests(unittest.TestCase):
    def setUp(self):
        self.mask = source_mask((M, M), [FIELD], 12.0)
        self.estrecha = _exposicion(3.0)
        self.ancha = _exposicion(6.0)

    def _peso(self, exposicion, con_modelo=True):
        doc, _psf, image = exposicion
        tabla = _flux_norm_table([image], [WAVE], CENTER, NORM, self.mask,
                                 model_doc=doc if con_modelo else None)
        return tabla["value"][0]

    def test_la_mascara_tapa_distinto_segun_el_ancho(self):
        f3 = unmasked_psf_fraction(self.estrecha[1], CENTER, NORM, self.mask)
        f6 = unmasked_psf_fraction(self.ancha[1], CENTER, NORM, self.mask)
        self.assertGreater(f3 - f6, 0.03)

    def test_el_peso_es_el_flujo_del_disco_entero(self):
        # 1 %: el fondo de las esquinas lleva algo de las alas de la Moffat ancha.
        self.assertAlmostEqual(self._peso(self.estrecha) / FLUX, 1.0, delta=0.01)
        self.assertAlmostEqual(self._peso(self.ancha) / FLUX, 1.0, delta=0.01)

    def test_dos_exposiciones_con_el_mismo_flujo_pesan_igual(self):
        nuevo = self._peso(self.estrecha) / self._peso(self.ancha)
        viejo = self._peso(self.estrecha, False) / self._peso(self.ancha, False)
        self.assertAlmostEqual(nuevo, 1.0, delta=0.005)
        # Lo que hacía el código hasta el 2026-11-27: la exposición de PSF ancha pesaba de menos.
        self.assertGreater(viejo, 1.05)

    def test_sin_mascara_el_modelo_no_cambia_nada(self):
        doc, _psf, image = self.ancha
        con = _flux_norm_table([image], [WAVE], CENTER, NORM, None, model_doc=doc)["value"][0]
        sin = _flux_norm_table([image], [WAVE], CENTER, NORM, None)["value"][0]
        self.assertEqual(con, sin)

    def test_la_etapa_pasa_el_modelo_de_la_exposicion(self):
        import inspect
        fuente = inspect.getsource(stage_e01_perobs.fit_one_observation)
        self.assertIn("_flux_norm_table(images, waves_ok, center, norm_radius, exclude, model_doc=model)", fuente)


if __name__ == "__main__":
    unittest.main()
