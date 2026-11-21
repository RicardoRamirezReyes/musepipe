"""G2: la velocidad sale del centro ajustado, no del primer momento (auditoría del 2026-11-18, punto 6).

`centroid_A` era el del ajuste gaussiano, pero `rv_kms` y su error salían del primer momento de la línea, que un
ala o la AO desplazan: el paper imprimía −24 ± 10 km/s donde el centro ajustado da −12 respecto a la sistémica.
Aquí una línea con un ala roja débil: el primer momento se va al rojo y el centro ajustado no.
"""

import unittest

import numpy as np

from musepipe.constants import C_KMS, fwhm_to_sigma
from musepipe.lines import measure_line


def gauss(wave, center, flux, sigma):
    return flux / (sigma * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((wave - center) / sigma) ** 2)


class LinesRvDelAjusteTests(unittest.TestCase):
    def setUp(self):
        self.wave = np.linspace(6400.0, 6720.0, 320)
        self.lsf = 2.5
        rng = np.random.default_rng(7)
        self.v = -20.0  # km/s, relativa a vsys = 0
        self.centro = 6562.8 * (1.0 + self.v / C_KMS)
        nucleo = gauss(self.wave, self.centro, 900.0, fwhm_to_sigma(self.lsf))
        ala = gauss(self.wave, self.centro + 3.0, 120.0, 1.5)  # ala roja: arrastra el primer momento
        self.flux = 200.0 + nucleo + ala + rng.normal(0.0, 1.0, self.wave.size)
        self.err = np.full_like(self.wave, 1.0)

    def test_rv_is_that_of_the_fitted_centre(self):
        m = measure_line(self.wave, self.flux, self.err, {"name": "Ha", "wave_A": 6562.8},
                         lsf_fwhm_A=self.lsf, n_mc=100, seed=1, wl_cal_err_kms=2.0)
        self.assertEqual(m.rv_source, "profile_fit")
        self.assertAlmostEqual(m.rv_kms, C_KMS * (m.centroid_A / 6562.8 - 1.0), places=6)
        self.assertLess(abs(m.rv_kms - self.v), 6.0)
        # el primer momento queda aparte y desplazado al rojo por el ala
        self.assertGreater(m.rv_moment_kms, m.rv_kms + 5.0)
        # el error de la velocidad sale del error del centro ajustado y del de la calibración
        self.assertAlmostEqual(m.rv_err_kms, float(np.hypot(C_KMS * m.centroid_err_A / 6562.8, 2.0)), places=9)


if __name__ == "__main__":
    unittest.main()
