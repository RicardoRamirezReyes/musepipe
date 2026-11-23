"""El Strehl de la primaria medido sobre los cubos (`scripts/strehl_primaria.py`, Tabla 2 del paper final; 2026-11-23).

Solo pruebas sintéticas, sin disco. Método A (el de la Tabla 2, el modelo de PSF del AO ajustado por C1): un modelo
casi limitado por difracción da un Strehl cercano a 1, el Strehl baja con r0, la tabla de un ajuste se interpola en
longitud de onda sin los bines que no convergieron, y la noche sale del nombre de la exposición. Método B (el píxel
más brillante, la comprobación): el modelo de Airy está normalizado, su fracción en el píxel es máxima con la fuente
en el centro del píxel, y una imagen sintética de Strehl conocido (núcleo de Airy integrado en el píxel más un halo
ancho) devuelve ese Strehl; también que el centro sub-píxel se recupera y que una fuente lejos del centro del píxel
no cuenta como centrada.
"""
import unittest

import numpy as np

from tests._datos import carga_script

PX_X, PX_Y = 0.02519, 0.02542       # arcsec, CD1_1 y CD2_2 de los cubos de MUSE NFM
LAM = 6520.0


def _imagen(sp, strehl, dx, dy, *, n=121, caja_airy=41, sigma_halo=12.0):
    """Fuente en el píxel central desplazada (dx, dy): strehl x Airy integrado en cada píxel + (1 - strehl) x
    gaussiana ancha. Flujo total 1."""
    c = n // 2
    img = np.zeros((n, n))
    h = caja_airy // 2
    for oy in range(-h, h + 1):
        for ox in range(-h, h + 1):
            img[c + oy, c + ox] = strehl * sp.fraccion_modelo(LAM, dx - ox, dy - oy, PX_X, PX_Y, submuestreo=15)
    yy, xx = np.indices(img.shape)
    g = np.exp(-((xx - c - dx) ** 2 + (yy - c - dy) ** 2) / (2 * sigma_halo**2))
    return img + (1 - strehl) * g / g.sum()


def _fila(lam, r0, ok=True, samp=0.68):
    return dict(lambda_A=str(lam), samp=str(samp), r0=str(r0), C="0.001", A="1.0", alpha="0.05", ratio="1.0",
                theta="0.0", beta="1.5", optimizer_success=str(ok))


class ModeloAOTests(unittest.TestCase):
    """Método A: el Strehl del modelo de PSF del AO (maoppy.Psfao) ajustado a cada exposición."""

    @classmethod
    def setUpClass(cls):
        cls.sp = carga_script("strehl_primaria")

    def test_casi_difraccion_da_casi_uno(self):
        s = self.sp.strehl_de_parametros([0.5, 1e-6, 1e-4, 0.05, 1.0, 0.0, 1.5], 0.68)
        self.assertGreater(s, 0.85)
        self.assertLessEqual(s, 1.0)

    def test_baja_con_r0(self):
        s = [self.sp.strehl_de_parametros([r0, 1e-3, 1.0, 0.05, 1.0, 0.0, 1.5], 0.68) for r0 in (0.3, 0.15, 0.08)]
        self.assertGreater(s[0], s[1])
        self.assertGreater(s[1], s[2])

    def test_interpola_y_salta_lo_que_no_convergio(self):
        a = self.sp.strehl_de_parametros([0.15, 0.001, 1.0, 0.05, 1.0, 0.0, 1.5], 0.68)
        b = self.sp.strehl_de_parametros([0.30, 0.001, 1.0, 0.05, 1.0, 0.0, 1.5], 0.68)
        filas = [_fila(6500, 0.15), _fila(6550, 0.05, ok=False), _fila(6600, 0.30)]
        self.assertAlmostEqual(self.sp.strehl_de_tabla(filas, 6520.0), a + 0.2 * (b - a), places=6)
        self.assertTrue(np.isnan(self.sp.strehl_de_tabla(filas, 7000.0)))

    def test_noche_de_exposicion(self):
        self.assertEqual(self.sp.noche_de_exposicion("2022-08-29_MUSE.2022-08-30T00:00:48.992"), "2022-08-29")
        self.assertEqual(self.sp.noche_de_exposicion("sin_fecha"), "?")


class ModeloTests(unittest.TestCase):
    """Método B: el píxel más brillante frente a un Airy integrado en el píxel."""

    @classmethod
    def setUpClass(cls):
        cls.sp = carga_script("strehl_primaria")

    def test_modelo_normalizado(self):
        """Casi todo el flujo del Airy cae en 41 x 41 píxeles (1 arcsec): la normalización es la del flujo total."""
        f = self.sp.fraccion_modelo(LAM, 0.0, 0.0, PX_X, PX_Y, caja=41, submuestreo=9)
        self.assertGreater(f, 0.98)
        self.assertLessEqual(f, 1.0 + 1e-3)

    def test_fraccion_maxima_en_el_centro(self):
        """La fracción en el píxel baja del centro al borde y a la esquina, y no depende del signo del desplazamiento."""
        fm = lambda dx, dy: self.sp.fraccion_modelo(LAM, dx, dy, PX_X, PX_Y)
        centro, medio, borde, esquina = fm(0, 0), fm(0.25, 0), fm(0.5, 0), fm(0.5, 0.5)
        self.assertGreater(centro, medio)
        self.assertGreater(medio, borde)
        self.assertGreater(borde, esquina)
        self.assertAlmostEqual(fm(0.3, -0.2), fm(-0.3, 0.2), places=6)
        # cerca del centro la fracción casi no cambia: por eso el valor de un bloque usa las exposiciones centradas
        self.assertLess((centro - fm(0.1, 0.1)) / centro, 0.1)

    def test_airy_perfecto_da_uno(self):
        img = _imagen(self.sp, 1.0, 0.1, -0.05)
        m = self.sp.strehl_de_imagen(img, LAM, PX_X, PX_Y, radio_total=55)
        self.assertAlmostEqual(m.strehl, 1.0, delta=0.03)
        self.assertTrue(m.centrada)

    def test_recupera_strehl_con_halo(self):
        for s in (0.05, 0.2):
            with self.subTest(strehl=s):
                img = _imagen(self.sp, s, 0.1, 0.15)
                m = self.sp.strehl_de_imagen(img, LAM, PX_X, PX_Y, radio_total=55)
                self.assertAlmostEqual(m.strehl / s, 1.0, delta=0.06)

    def test_centro_subpixel_y_fase(self):
        """El ajuste gaussiano recupera el desplazamiento, y una fuente lejos del centro del píxel no cuenta."""
        for (dx, dy, centrada) in ((0.1, -0.1, True), (0.4, -0.35, False)):
            with self.subTest(dx=dx, dy=dy):
                img = _imagen(self.sp, 0.2, dx, dy)
                m = self.sp.strehl_de_imagen(img, LAM, PX_X, PX_Y, radio_total=55)
                self.assertAlmostEqual(m.dx, dx, delta=0.1)
                self.assertAlmostEqual(m.dy, dy, delta=0.1)
                self.assertEqual(m.centrada, centrada)


if __name__ == "__main__":
    unittest.main()
