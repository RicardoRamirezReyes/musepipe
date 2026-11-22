"""Las bandas moleculares de la regla de ventanas de E2/T5, verificadas contra las fuentes (spec E2 v4).

La v3 llevaba una lista de memoria que suponía todas las bandas degradadas al rojo. Verificada el 2026-11-22 (Pearse &
Gaydon 1941; Phillips 1969; Keenan & Schroeder 1952; Kirkpatrick et al. 1991, 1999; Reid et al. 1995): el TiO estaba
bien, el CaH se degrada al violeta, «CaH 6750» era el borde de un canal (6750-7050 Å) y el VO es un canal (7334-7534 Å).
Con la lista verificada quedan 6100 y 6125 Å. Sin datos reales.
"""

import unittest

from musepipe import placebo_windows as pw

TIO_DE_LA_V3 = (6159.0, 6187.0, 6651.0, 6681.0, 7054.0, 7088.0, 7126.0)


class ListaVerificadaTests(unittest.TestCase):
    def test_la_lista_esta_verificada_y_cada_banda_trae_su_fuente(self):
        self.assertTrue(pw.MOLECULAR_HEADS_VERIFIED)
        for especie, _sistema, cabeza, sombreado, fuente in pw.MOLECULAR_HEADS:
            self.assertIn(sombreado, ("red", "violet"), (especie, cabeza))
            self.assertTrue(fuente.strip(), (especie, cabeza))
            self.assertTrue(6100.0 <= cabeza <= 7600.0, (especie, cabeza))
        for especie, _sistema, desde, hasta, fuente in pw.MOLECULAR_TROUGHS:
            self.assertLess(desde, hasta, especie)
            self.assertTrue(fuente.strip(), especie)

    def test_el_cah_va_al_violeta_y_el_tio_y_el_vo_al_rojo(self):
        for especie, _s, cabeza, sombreado, _f in pw.MOLECULAR_HEADS:
            esperado = "violet" if especie == "CaH" else "red"
            self.assertEqual(sombreado, esperado, (especie, cabeza))

    def test_una_cabeza_al_violeta_excluye_hacia_el_azul(self):
        a, b = pw._molecular_interval_A(7000.0, "violet")
        self.assertEqual((a, b), (7000.0 - pw.MOLECULAR_VIOLET_EXTENT_A, 7000.0 + pw.MARGIN_A))
        a, b = pw._molecular_interval_A(7000.0, "red")
        self.assertEqual((a, b), (7000.0 - pw.MARGIN_A, 7000.0 + pw.MOLECULAR_RED_EXTENT_A))
        with self.assertRaises(ValueError):
            pw._molecular_interval_A(7000.0, "rojo")

    def test_cah_6750_ya_no_es_una_cabeza_y_hay_dos_canales(self):
        self.assertNotIn(6750.0, pw.MOLECULAR_HEADS_A["CaH"])
        canales = {(e, a, b) for e, _s, a, b, _f in pw.MOLECULAR_TROUGHS}
        self.assertIn(("CaH", 6750.0, 7050.0), canales)
        self.assertIn(("VO", 7334.0, 7534.0), canales)

    def test_las_cabezas_de_tio_de_la_v3_siguen(self):
        for vieja in TIO_DE_LA_V3:
            self.assertLess(min(abs(vieja - h) for h in pw.MOLECULAR_HEADS_A["TiO"]), 0.6, vieja)


class VentanasDeLaV4Tests(unittest.TestCase):
    def test_quedan_6100_y_6125(self):
        self.assertEqual(pw.placebo_centers_A(), [6100.0, 6125.0])
        self.assertEqual(len(pw.placebo_centers_A(molecular=False)), 22)

    def test_por_que_salen_las_de_la_v3(self):
        self.assertTrue(pw.exclusion_reason(7025.0).startswith("molecular:CaH"))
        self.assertTrue(pw.exclusion_reason(7000.0).startswith("molecular:CaH"))
        self.assertTrue(pw.exclusion_reason(6825.0).startswith("molecular:CaH"))
        for c in (7450.0, 7475.0, 7500.0, 7525.0, 7550.0):
            self.assertTrue(pw.exclusion_reason(c).startswith("molecular:VO"), c)

    def test_la_razon_es_la_banda_mas_cercana(self):
        # 6400 toca TiO 6358 (al rojo) y las dos cabezas del CaH B-X (al violeta); la más cercana es 6389.3
        self.assertEqual(pw.molecular_reason(6400.0), "molecular:CaH 6389")
        self.assertEqual(pw.molecular_reason(7450.0), "molecular:VO 7334-7534")
        self.assertIsNone(pw.molecular_reason(6100.0))

    def test_lineas_y_telluricas_van_antes(self):
        self.assertTrue(pw.exclusion_reason(6700.0).startswith("line:"))
        self.assertTrue(pw.exclusion_reason(7575.0).startswith("telluric:O₂ A"))


class QcTests(unittest.TestCase):
    def test_el_qc_lleva_la_regla_entera(self):
        r = pw.rule_summary()
        self.assertTrue(r["molecular_heads_verified"])
        self.assertEqual(len(r["molecular_heads"]), len(pw.MOLECULAR_HEADS))
        self.assertEqual(len(r["molecular_troughs"]), len(pw.MOLECULAR_TROUGHS))
        self.assertEqual(r["molecular_violet_extent_A"], pw.MOLECULAR_VIOLET_EXTENT_A)
        self.assertEqual(r["wavelength_scale"], "air")
        self.assertEqual(set(r["molecular_heads_A"]), {"TiO", "CaH", "VO"})
        self.assertIn("spec_E2_v4", r["source"])


if __name__ == "__main__":
    unittest.main()
