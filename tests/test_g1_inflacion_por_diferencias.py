"""G1: la inflación espacial del ruido se mide sobre diferencias de canales, no sobre el halo (auditoría 2026-11-18).

G1 aplicaba `spatial_inflation_by_box` a una mediana de continuo en una esquina sin restar: medía el gradiente y
la estructura suave del halo (5.5 en 3x3 y 19 en 5x5 en los dos runs del paper) y no la correlación del ruido
(1.7 y 1.8 con diferencias de canales adyacentes). Aquí: ruido blanco más un halo estático fuerte, y ruido
correlacionado a propósito.
"""

import unittest

import numpy as np
from scipy.ndimage import uniform_filter

from musepipe.covariance import spatial_inflation_by_box, spatial_inflation_from_channel_differences


def cubo(ruido_correlacionado=False, n=60, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:60, 0:60]
    halo = 10.0 * (yy + xx) / 60.0 + 3.0 * np.sin(yy / 9.0)  # estático, muy por encima del ruido
    planos = []
    for _ in range(n):
        r = rng.normal(0.0, 1.0, (60, 60))
        if ruido_correlacionado:
            r = uniform_filter(r, size=2, mode="reflect")
        planos.append(halo + r)
    return np.asarray(planos)


class G1InflacionPorDiferenciasTests(unittest.TestCase):
    def test_white_noise_under_a_static_halo_gives_about_one(self):
        c = cubo()
        out = spatial_inflation_from_channel_differences(c)
        self.assertAlmostEqual(out["by_box"][3], 1.0, delta=0.2)
        self.assertAlmostEqual(out["by_box"][5], 1.0, delta=0.3)
        self.assertEqual(out["n_pairs"], 30)
        # lo de antes, sobre la mediana: el halo, no el ruido
        antes = spatial_inflation_by_box(np.median(c, axis=0), boxes=(3, 5))
        self.assertGreater(antes[3], 3.0)

    def test_correlated_noise_is_measured_as_such(self):
        out = spatial_inflation_from_channel_differences(cubo(ruido_correlacionado=True))
        self.assertGreater(out["by_box"][3], 2.0)


if __name__ == "__main__":
    unittest.main()
