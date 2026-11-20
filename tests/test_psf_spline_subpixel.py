"""La PSF en una fase subpíxel: spline cúbica, no bilineal (auditoría del 2026-11-18).

Con `map_coordinates(order=1)` el modelo evaluado en la fase real de la compañera salía más ancho que el de C1: la
caja 3x3 recogía un 6-8 % menos y la apcorr, los pesos de optimal y las plantillas de psffit salían ~7 % altos.
Aquí la referencia es el desplazamiento EXACTO que hace maoppy (un desplazamiento de Fourier de la OTF antes de
muestrear), con los mismos parámetros, rejilla y normalización que usa el pipeline.
"""

import unittest

import numpy as np

from musepipe.psf import (
    PSF_SPLINE_ORDER,
    _psfao_image_cached,
    _psfao_params_at,
    build_mixture_model_document,
    evaluate_psf_model,
)

NORM_RADIUS = 25.0
# los de un bin de C1 cerca de Hα (los mismos de test_psf_centrado)
PARAMS = [0.228, 0.0103, 7.75, 1e-5, 0.828, 0.464, 1.6]
NAMES = ["r0", "C", "A", "alpha", "ratio", "theta", "beta"]
FASE = (0.3, -0.2)  # (y, x), la fase de una compañera fuera de la rejilla


def psfao_doc():
    return {
        "form": "psfao",
        "system": "muse_nfm",
        "param_names": NAMES,
        "norm_radius_px": NORM_RADIUS,
        "psfao_wave_bin_A": 100.0,
        "smoothed_poly": {n: [float(v)] for n, v in zip(NAMES, PARAMS)},
    }


def caja3(fy, fx):
    """Desplazamientos de los nueve spaxels de una caja 3x3 centrada en el spaxel entero de la fuente."""

    dy, dx = np.mgrid[-1:2, -1:2].astype(float)
    return dy - fy, dx - fx


def exacta_caja3(lam, fy, fx):
    """Fracción en la caja 3x3 con el desplazamiento exacto de maoppy, normalizada como el pipeline."""

    from maoppy.instrument import muse_nfm
    from maoppy.psfmodel import Psfao

    w_eff = round(lam / 100.0) * 100.0
    x = _psfao_params_at(psfao_doc(), w_eff, NAMES)
    samp = float(muse_nfm.samp(w_eff * 1e-10))
    npix = 2 * (int(np.ceil(NORM_RADIUS)) + 2)
    _img, total, c = _psfao_image_cached(
        tuple(round(v, 10) for v in x), npix, "muse_nfm", round(samp, 10), round(NORM_RADIUS, 6))
    model = Psfao((npix, npix), system=muse_nfm, samp=samp)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        img = np.asarray(model(x, dx=fx, dy=fy), dtype=np.float64)
    return float(img[c - 1:c + 2, c - 1:c + 2].sum() / total), _img, total, c


class PsfSplineSubpixelTests(unittest.TestCase):
    def setUp(self):
        try:
            import maoppy  # noqa: F401
        except Exception:  # pragma: no cover - entorno sin maoppy
            self.skipTest("maoppy no disponible")

    def test_the_order_is_cubic(self):
        self.assertEqual(PSF_SPLINE_ORDER, 3)

    def test_box3_at_a_subpixel_phase_matches_the_exact_shift(self):
        from scipy.ndimage import map_coordinates

        for lam in (6562.8, 8500.0):
            with self.subTest(lam=lam):
                dy, dx = caja3(*FASE)
                pipeline = float(np.sum(evaluate_psf_model(psfao_doc(), lam, dy, dx)))
                exacta, img, total, c = exacta_caja3(lam, *FASE)
                self.assertAlmostEqual(pipeline / exacta, 1.0, delta=0.003)
                # la prueba discrimina: la bilineal de antes se separa más de un 3 %
                bilineal = float(np.sum(map_coordinates(img, [(c + dy).ravel(), (c + dx).ravel()], order=1,
                                                         mode="constant", cval=0.0)) / total)
                self.assertGreater(abs(bilineal / exacta - 1.0), 0.03)

    def test_on_the_integer_grid_nothing_changes(self):
        dy, dx = np.mgrid[-6:7, -6:7].astype(float)
        vals = evaluate_psf_model(psfao_doc(), 6562.8, dy, dx)
        exacta, img, total, c = exacta_caja3(6562.8, 0.0, 0.0)
        np.testing.assert_allclose(vals, img[c - 6:c + 7, c - 6:c + 7] / total, rtol=1e-9, atol=1e-14)

    def test_a_one_component_mixture_is_that_psfao_at_a_subpixel_phase(self):
        model = psfao_doc()
        doc = build_mixture_model_document(
            [{"exposure_id": "solo", "weight": 300.0,
              "flux_norm": {"lambda_A": [4800.0, 9300.0], "value": [1.0, 1.0]}, "model": model}],
            norm_radius_px=NORM_RADIUS, system="muse_nfm", wave_bin_A=100.0,
        )
        dy, dx = np.mgrid[-20:21, -20:21].astype(float)
        dy, dx = dy - FASE[0], dx - FASE[1]
        np.testing.assert_allclose(evaluate_psf_model(doc, 6562.8, dy, dx),
                                   evaluate_psf_model(model, 6562.8, dy, dx), rtol=1e-9, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
