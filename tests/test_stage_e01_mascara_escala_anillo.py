"""C1: la escala del modelo de la mezcla cuando una fuente de campo cae dentro del radio de normalización.

El residuo del anillo de la mezcla (`mixture_ring_residual_pct_median`) comparaba el dato con una PSF normalizada a 1
en el disco ENTERO de `psf_norm_radius_px`, multiplicada por el flujo del dato en ese disco medido CON la máscara de
fuentes. En ROXs 42B la estrella de campo está a 16 px de la primaria y la máscara de 15 px tapaba el 23–32 % del
disco: el modelo salía a 0.68–0.77 de su escala y el QC publicaba 72.5 % donde, con las dos sumas bajo la misma
máscara, es 36 % (medido el 2026-11-25, `~/muse_sesion_20261125/anillo_42bb/`). Un número tiene que medir lo que
dice medir: aquí se fija con una escena sintética en la que el modelo ES la PSF verdadera, así que el anillo
tiene que dar ~0 y la escala tiene que ser la verdadera.
"""

import inspect
import unittest

import numpy as np

from musepipe.psf import (
    companion_ring_metric,
    encircled_energy,
    evaluate_psf_model,
    source_mask,
    unmasked_psf_fraction,
)
from musepipe.stages import stage_e01_psf
from musepipe.stages.stage_e01_psf import _mixture_bin_models
from test_psf_mixture import moffat_doc

N = 121
PRIMARY = (60.0, 60.0)
COMPANION = (60.0, 14.0)      # a 46 px: su máscara de 15 px no entra en el disco de 25 px
FIELD = (60.0, 76.0)          # a 16 px, como la estrella de campo de ROXs 42B
NORM = 25.0
MASK = 15.0
FLUX = 1.0e5
WAVE = 7000.0


def _escena(background):
    yy, xx = np.indices((N, N), dtype=np.float64)
    doc = moffat_doc(5.0, norm_radius=NORM)
    psf = evaluate_psf_model(doc, WAVE, yy - PRIMARY[0], xx - PRIMARY[1])
    # La fuente de campo, compacta: lo que se prueba es la máscara, no sus alas.
    s = 1.2
    field = 3.0e4 * np.exp(-0.5 * ((yy - FIELD[0]) ** 2 + (xx - FIELD[1]) ** 2) / s ** 2) / (2 * np.pi * s * s)
    data = FLUX * psf + field + background
    mask = source_mask((N, N), [COMPANION, FIELD], MASK)
    flux = encircled_energy(data, PRIMARY, [NORM], background=background, exclude_mask=mask)[0]
    return doc, psf, data, mask, flux


class FraccionFueraDeLaMascaraTests(unittest.TestCase):
    def test_sin_mascara_vale_uno(self):
        _doc, psf, _data, _mask, _flux = _escena(0.0)
        self.assertEqual(unmasked_psf_fraction(psf, PRIMARY, NORM, None), 1.0)

    def test_la_mascara_de_la_fuente_de_campo_tapa_parte_del_disco(self):
        _doc, psf, _data, mask, _flux = _escena(0.0)
        fraccion = unmasked_psf_fraction(psf, PRIMARY, NORM, mask)
        # Si no tapara nada la prueba no probaría nada.
        self.assertLess(fraccion, 0.9)
        self.assertGreater(fraccion, 0.5)

    def test_una_mascara_fuera_del_disco_no_cambia_nada(self):
        _doc, psf, _data, _mask, _flux = _escena(0.0)
        lejos = source_mask((N, N), [COMPANION], MASK)
        self.assertAlmostEqual(unmasked_psf_fraction(psf, PRIMARY, NORM, lejos), 1.0, places=12)


class EscalaDeLaMezclaTests(unittest.TestCase):
    def test_el_modelo_recupera_la_escala_verdadera(self):
        doc, psf, _data, mask, flux = _escena(2.0)
        modelo = _mixture_bin_models(doc, [WAVE], (N, N), PRIMARY, [flux], [2.0],
                                     norm_radius_px=NORM, exclude_mask=mask)[0]
        verdad = FLUX * psf + 2.0
        self.assertLess(np.max(np.abs(modelo - verdad)) / np.max(FLUX * psf), 1e-6)

    def test_el_anillo_da_cero_cuando_el_modelo_es_la_psf_verdadera(self):
        # Fondo 0: a 46 px el halo es débil y un fondo lo taparía todo.
        doc, psf, data, mask, flux = _escena(0.0)
        verdad = FLUX * psf
        nuevo = _mixture_bin_models(doc, [WAVE], (N, N), PRIMARY, [flux], [0.0],
                                    norm_radius_px=NORM, exclude_mask=mask)[0]
        # Lo que hacía el código hasta el 2026-11-27: escala = flujo enmascarado, sin dividir por la fracción.
        viejo = _mixture_bin_models(doc, [WAVE], (N, N), PRIMARY, [flux], [0.0],
                                    norm_radius_px=NORM, exclude_mask=None)[0]

        def anillo(modelo):
            return companion_ring_metric(verdad, modelo, PRIMARY, COMPANION, width_px=3.0,
                                         source_exclusion_radius_px=10.0)["median_pct"]

        self.assertLess(anillo(nuevo), 0.1)
        fraccion = unmasked_psf_fraction(psf, PRIMARY, NORM, mask)
        # El error del QC viejo: ~1/(1 − tapado) − 1, que aquí son decenas de por ciento.
        self.assertAlmostEqual(anillo(viejo), 100.0 * (1.0 / fraccion - 1.0), delta=1.0)
        self.assertGreater(anillo(viejo), 20.0)

    def test_la_etapa_pasa_la_misma_mascara_a_las_dos_evaluaciones(self):
        """La mezcla y el ajuste al combinado se escalan con la máscara del flujo."""

        fuente = inspect.getsource(stage_e01_psf._per_observation_model)
        self.assertEqual(fuente.count("norm_radius_px=norm_radius_px, exclude_mask=ee_mask"), 2)
        # Y la máscara es la misma con la que se midió el flujo.
        self.assertIn("exclude_mask=ee_mask,", fuente)


if __name__ == "__main__":
    unittest.main()
