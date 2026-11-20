"""G2: la escala empírica no tiene el sesgo del máximo de 33 (auditoría del 2026-11-18, punto 7).

`empirical_scale` tomaba el cuantil 99 de los z de los controles —con 33, su máximo— y lo dividía por 2.326. El
máximo de 33 gaussianas vale en media 2.07: la inflación salía 0.89 ± 0.21 con controles que dispersan
exactamente lo que dice el error, y los límites de G2 quedaban ~10 % apretados. Ahora es la dispersión de los z
alrededor de cero, y `fap_empirical` lleva el +1 de E1.
"""

import unittest

import numpy as np

from musepipe.lines import Z_GAUSS_99, empirical_scale


class G2EscalaSinSesgoTests(unittest.TestCase):
    def test_unit_gaussian_controls_give_inflation_one_on_average(self):
        rng = np.random.default_rng(11)
        nuevo, viejo = [], []
        for _ in range(2000):
            z = rng.normal(0.0, 1.0, 33)
            nuevo.append(empirical_scale(z)["sigma_inflation"])
            viejo.append(np.max(z) / Z_GAUSS_99)  # lo de antes, con n = 33
        self.assertAlmostEqual(float(np.mean(nuevo)), 1.0, delta=0.02)
        self.assertLess(float(np.mean(viejo)), 0.92)  # el sesgo que se quita: 0.89

    def test_a_common_offset_of_the_controls_counts_as_noise(self):
        z = np.random.default_rng(2).normal(0.0, 1.0, 33)
        self.assertGreater(empirical_scale(z + 2.0)["sigma_inflation"], 2.0)

    def test_fap_empirical_has_the_plus_one(self):
        z = np.random.default_rng(3).normal(0.0, 1.0, 33)
        esc = empirical_scale(z, object_z=50.0)
        self.assertAlmostEqual(esc["fap_empirical"], 1.0 / 34.0)
        self.assertEqual(esc["inflation_estimator"], "rms_about_zero")


if __name__ == "__main__":
    unittest.main()
