"""E1, E3 y G2 pesan el filtro adaptado con `flux_err_stat`, no con `flux_err_total` (auditoría del 2026-11-18).

`flux_err_total` de D2 suma en cuadratura el término multiplicativo de la PSF (`sys_psf`, ~9.4 % del flujo)
también sobre la propia línea: en el pico de Hα de ROXs 12 b el error pasaba de 46 a 89 y el núcleo de la línea
pesaba ~4 veces menos que sus alas. Aquí una línea fuerte infla `flux_err_total` justo en el núcleo; el filtro
tiene que dar lo mismo que con el error estadístico y decir de qué columna lo sacó.
"""

import unittest

import numpy as np

from musepipe.stages.stage_h01_detect import (
    MATCHED_FILTER_ERROR_COLUMN,
    _good_detection_mask,
    analyze_halpha_method,
    matched_filter_error,
    matched_filter_point,
)

from tests.test_h01_helpers import h01_controls, h01_product


def producto_con_linea(flujo=40.0, lsf=2.5):
    p = h01_product(signal_flux=flujo, lsf_fwhm_A=lsf)
    stat = np.full(p.wave_A.size, 0.5)
    # el término de PSF de D2: un 9.4 % del flujo, también en la línea
    total = np.hypot(stat, 0.094 * np.abs(p.flux) * 10.0)
    p.extra_columns["flux_err_stat"] = stat
    p.extra_columns["flux_err_total"] = total
    return p


class FiltroPesaConErrorEstadisticoTests(unittest.TestCase):
    def test_the_column_is_the_statistical_one(self):
        self.assertEqual(MATCHED_FILTER_ERROR_COLUMN, "flux_err_stat")

    def test_a_d2_product_gives_flux_err_stat(self):
        p = producto_con_linea()
        err, columna = matched_filter_error(p)
        self.assertEqual(columna, "flux_err_stat")
        np.testing.assert_array_equal(err, p.extra_columns["flux_err_stat"])
        # y no `flux_err`, que D2 escribe igual a `flux_err_total`
        self.assertFalse(np.allclose(err, p.extra_columns["flux_err_total"]))

    def test_a_product_without_d2_columns_gives_flux_err_and_says_so(self):
        p = h01_product()
        p.extra_columns.pop("flux_err_total")
        err, columna = matched_filter_error(p)
        self.assertEqual(columna, "flux_err")
        np.testing.assert_array_equal(err, p.flux_err)

    def test_e1_sigma_is_that_of_the_statistical_error(self):
        lsf = 2.5
        p = producto_con_linea(lsf=lsf)
        r = analyze_halpha_method("psffit", p, h01_controls(n_controls=40, noise=0.5),
                                  rv_sys_kms=0.0, lsf_fwhm_A=lsf, width_factors=(1.0,))
        centro = r.row["peak_wave_A"]
        good = _good_detection_mask(p)
        _f, s_stat, _z = matched_filter_point(p.wave_A, p.flux, p.extra_columns["flux_err_stat"], centro, lsf, good)
        _f, s_total, _z = matched_filter_point(p.wave_A, p.flux, p.extra_columns["flux_err_total"], centro, lsf, good)
        self.assertAlmostEqual(r.row["matched_sigma"], s_stat, places=12)
        self.assertGreater(s_total, 1.2 * s_stat)  # la prueba discrimina
        # una línea con la forma de la plantilla se recupera entera con cualquier peso
        self.assertAlmostEqual(r.row["matched_flux"], 40.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
