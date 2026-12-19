"""Cambio 2 de la re-corrida final: el borrón por exposición (`musepipe/blur.py`).

Lo que se fija aquí (plan de la re-corrida, § 3, fila 2):

* **Sintético.** σ = 0 es la identidad exacta (convolución y modelo); una gaussiana convolucionada tiene los segundos
  momentos que dice la suma de varianzas, con σ_r en la dirección dada; un borrón conocido se recupera (sin ruido a
  1e-4 px, con ruido como en la prueba del prototipo); la binaria se separa; la regla de la noche elige lo que dice
  (la propia si es fiable, si no la mediana de su noche, error si una noche no tiene ninguna fiable o si las filas
  no son las de las exposiciones pedidas).
* **Real (los runs del ensayo).** La medida reproduce `borron_<obj>.json` del prototipo (`nucleo.py`, banda
  principal) y los núcleos son los que usó el ensayo del 17-12 (`K` en `salida/<obj>_<exp>.npz`). En ROXs 12 b, quitar
  la exposición que la re-corrida deja fuera no cambia el núcleo de ninguna de las otras 26.
"""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from musepipe import blur as B
from tests._datos import raiz_proyecto

# ------------------------------------------------------------------ literales (con su origen)
#: Los runs sobre los que midió el prototipo (`nucleo.py`, `RUNS`, 15-12) y corrió el ensayo (17-12).
RUN_DEL_PROTOTIPO = {"12b": "ROXs12b_sin270_20261115", "42Bb": "ROXs42Bb_sinbanda_20261111"}
#: La exposición de ROXs 12 b que la re-corrida deja fuera (plan de pruebas del 16-12; `arma.py`, `FUERA`).
FUERA_12B = "2022-08-29_MUSE.2022-08-30T01:26:20.345"
#: Medido el 19-12 con este módulo: 0.0 en todo. Margen por si el álgebra lineal cambia de hilos o de máquina.
TOL_REAL = 1e-9

BORRON = Path(os.environ.get("MUSE_BORRON_PROTOTIPO", "~/muse_noche_20261216_psf_companero")).expanduser()
ENSAYO = Path(os.environ.get("MUSE_ENSAYO_RECORRIDA", "~/muse_noche_20261217_ensayo")).expanduser()


def _hay_datos():
    falta = [r for r in RUN_DEL_PROTOTIPO.values() if not (raiz_proyecto() / "runs" / r / "stages").is_dir()]
    if falta:
        return False, f"sin los runs del prototipo {falta} en {raiz_proyecto()} (define MUSE_PROJECT_ROOT)"
    sin = [k for k in RUN_DEL_PROTOTIPO if not (BORRON / f"borron_{k}.json").exists()]
    if sin:
        return False, f"sin borron_{sin[0]}.json en {BORRON} (define MUSE_BORRON_PROTOTIPO)"
    if not (ENSAYO / "salida").is_dir():
        return False, f"sin {ENSAYO}/salida (define MUSE_ENSAYO_RECORRIDA)"
    return True, ""


_OK, _MOTIVO = _hay_datos()
requiere_datos = unittest.skipUnless(_OK, _MOTIVO)


# ------------------------------------------------------------------ sintéticos
def _moffat(half=B.STAMP_HALF_PX, alpha=2.0, beta=2.5, centro=(0.0, 0.0)):
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    P = (1 + ((yy - centro[0]) ** 2 + (xx - centro[1]) ** 2) / alpha ** 2) ** -beta
    return P / P.sum()


def _gauss(shape, c, s):
    yy, xx = np.indices(shape, dtype=float)
    return np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * s ** 2))


def _momentos(img, c, ang):
    yy, xx = np.indices(img.shape, dtype=float)
    u = (yy - c[0]) * np.cos(ang) + (xx - c[1]) * np.sin(ang)
    v = -(yy - c[0]) * np.sin(ang) + (xx - c[1]) * np.cos(ang)
    return float((img * u ** 2).sum() / img.sum()), float((img * v ** 2).sum() / img.sum())


class ConvolutionTests(unittest.TestCase):
    def test_sigma_cero_es_la_identidad_exacta(self):
        g = np.random.default_rng(3).normal(size=(4, 81, 81))
        out = B.convolve_blur(g, 0.0, 0.0, 0.7, npad=128)
        np.testing.assert_array_equal(out, g)
        self.assertIsNot(out, g)
        np.testing.assert_array_equal(B.convolve_blur(g[0], 0.0, 0.0, 0.7, npad=128), g[0])

    def test_momentos_de_una_gaussiana(self):
        # La prueba VK (a) de `etapa1_borron.py`: σ_r a lo largo de `angle`, σ_t perpendicular, varianzas que suman.
        c, s0 = (40.3, 39.6), 1.5
        g = _gauss((81, 81), c, s0)[None]
        for ang in (np.deg2rad(30.0), 0.0, np.deg2rad(-120.0)):
            b = B.convolve_blur(g, 0.5, 0.9, ang, npad=128)[0]
            mu, mv = _momentos(b, c, ang)
            with self.subTest(angulo=ang):
                self.assertAlmostEqual(mu / (s0 ** 2 + 0.5 ** 2), 1.0, delta=1e-5)
                self.assertAlmostEqual(mv / (s0 ** 2 + 0.9 ** 2), 1.0, delta=1e-5)
                self.assertLessEqual(abs(b.sum() / g.sum() - 1), 1e-8)

    def test_sigma_r_sigue_la_direccion(self):
        c, s0 = (40.0, 40.0), 1.5
        g = _gauss((81, 81), c, s0)
        d = (3.0, -4.0)                                   # primaria → compañero: (dy, dx)
        b = B.convolve_blur(g, 0.8, 0.0, B.direction_angle(d), npad=128)
        mu, mv = _momentos(b, c, B.direction_angle(d))
        self.assertAlmostEqual(mu / (s0 ** 2 + 0.8 ** 2), 1.0, delta=1e-5)
        self.assertAlmostEqual(mv / s0 ** 2, 1.0, delta=1e-5)

    def test_entradas_que_no_valen(self):
        g = np.zeros((2, 81, 81))
        with self.assertRaises(B.BlurError):
            B.convolve_blur(g, 0.5, 0.5, 0.0, npad=64)
        with self.assertRaises(B.BlurError):
            B.convolve_blur(g, -0.1, 0.5, 0.0, npad=128)
        with self.assertRaises(B.BlurError):
            B.convolve_blur(np.zeros(5), 0.5, 0.5, 0.0, npad=128)


class ModelTests(unittest.TestCase):
    def _escena(self, sr, st, a=5e4, c=(40.3, 39.6), plano=50.0):
        P = _moffat()
        mod = B.BlurModel(P, (B.STAMP_HALF_PX, B.STAMP_HALF_PX), B.direction_angle((1.0, 1.0)))
        img = np.full((80, 80), plano)
        Yi, Xi, hm = 40, 40, B.FIT_HALF_PX
        img[Yi - hm:Yi + hm + 1, Xi - hm:Xi + hm + 1] += mod.image(a, c[0], c[1], sr, st, Yi, Xi)
        return mod, img

    def test_sin_borron_es_la_primaria_desplazada(self):
        P = _moffat()
        mod = B.BlurModel(P, (B.STAMP_HALF_PX, B.STAMP_HALF_PX), 0.4)
        hp, hm = B.STAMP_HALF_PX, B.FIT_HALF_PX
        img = mod.image(2.0, 30.0, 50.0, 0.0, 0.0, 30, 50)
        np.testing.assert_allclose(img, 2.0 * P[hp - hm:hp + hm + 1, hp - hm:hp + hm + 1], rtol=0, atol=1e-15)

    def test_borron_conocido_sin_ruido(self):
        # En σ = 0 el modelo solo depende de σ² (derivada nula): allí basta con ≤ 1e-3 px (σ² ≤ 1e-6 px²).
        for sr, st in ((0.8, 0.3), (0.3, 0.8), (1.2, 1.2), (0.5, 0.0)):
            mod, img = self._escena(sr, st)
            r = B.fit_blur(mod, img, np.ones_like(img), (40.0, 40.0))
            with self.subTest(sr=sr, st=st):
                self.assertTrue(r["ok"])
                self.assertAlmostEqual(r["sigma_r_px"], sr, delta=1e-4 if sr else 1e-3)
                self.assertAlmostEqual(r["sigma_t_px"], st, delta=1e-4 if st else 1e-3)
                self.assertAlmostEqual(r["y_px"], 40.3, delta=1e-5)
                self.assertAlmostEqual(r["x_px"], 39.6, delta=1e-5)
                self.assertAlmostEqual(r["fwhm_px"], B.FWHM_PER_SIGMA * np.sqrt((r["sigma_r_px"] ** 2
                                                                               + r["sigma_t_px"] ** 2) / 2), places=12)

    def test_borron_conocido_con_ruido(self):
        # La prueba del prototipo (`nucleo.prueba`, semilla 1): allí salió a ≤ 0.007 px.
        rng = np.random.default_rng(1)
        for sr, st in ((0.0, 0.0), (0.8, 0.3), (0.3, 0.8), (1.2, 1.2)):
            mod, img = self._escena(sr, st)
            img = img + rng.normal(0, 5.0, img.shape)
            r = B.fit_blur(mod, img, np.full(img.shape, 25.0), (40.0, 40.0))
            with self.subTest(sr=sr, st=st):
                self.assertTrue(r["ok"])
                self.assertLessEqual(abs(r["sigma_r_px"] - sr), 0.03)
                self.assertLessEqual(abs(r["sigma_t_px"] - st), 0.03)

    def test_sin_pixeles_no_hay_ajuste(self):
        mod, img = self._escena(0.5, 0.5)
        img[:] = np.nan
        r = B.fit_blur(mod, img, np.ones_like(img), (40.0, 40.0))
        self.assertFalse(r["ok"])
        self.assertIn("reason", r)
        r = B.fit_blur(mod, np.ones((80, 80)), np.ones((80, 80)), (3.0, 40.0))
        self.assertFalse(r["ok"])


class PrimaryTests(unittest.TestCase):
    def test_estampa_y_centroide(self):
        # El centroide en un disco de 2.5 px tira hacia el centro del píxel (aquí ~0.2 px), como en el prototipo:
        # solo dice dónde está P dentro de su recorte, y el centro ajustado del compañero lo absorbe (σ no cambia;
        # lo comprueba `MeasureImageTests`).
        img = np.zeros((200, 200))
        c = (100.3, 99.6)
        img += 1e6 * _gauss(img.shape, c, 1.6)
        img[0, 0] = np.nan
        P, cP, cs = B.primary_stamp(img, (100.0, 100.0))
        self.assertEqual(P.shape, (2 * B.STAMP_HALF_PX + 1,) * 2)
        self.assertAlmostEqual(float(P.sum()), 1.0, places=12)
        np.testing.assert_allclose(cs, c, atol=0.25)
        np.testing.assert_allclose(cP, cs - np.round(cs) + B.STAMP_HALF_PX, atol=0)
        with self.assertRaisesRegex(B.BlurError, "centroide"):
            B.primary_stamp(img, (5.0, 100.0))               # ahí no hay luz
        borde = 1e6 * _gauss(img.shape, (5.2, 100.1), 1.6)
        with self.assertRaisesRegex(B.BlurError, "se sale"):
            B.primary_stamp(borde, (5.0, 100.0))

    def test_separa_la_binaria(self):
        # ROXs 42B: B a (−1.71, −1.07) px de A con f ≈ 0.157 en 8400–8900 Å.
        f, off = 0.157, np.array([-1.7095, -1.0682])
        A = _gauss((25, 25), (12.0, 12.0), 1.8)
        escena = A + f * ndimage.shift(A, off, order=3, mode="constant", cval=0.0)
        sep = B.separate_primary(escena[None], np.array([f]), off)[0]
        antes = float(np.max(np.abs(escena - A)))
        despues = float(np.max(np.abs(sep - A)))
        self.assertLessEqual(despues, 0.02 * antes)
        np.testing.assert_array_equal(B.separate_primary(escena[None], np.array([0.0]), off)[0], escena)

    def test_la_binaria_en_la_banda(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stage_e01_psfao_params.csv"
            with open(p, "w", newline="") as h:
                w = csv.writer(h)
                w.writerow(["lambda_A", "flux_ratio"])
                for lam in np.arange(5000.0, 9301.0, 100.0):
                    w.writerow([lam, 0.05 + 1e-5 * (lam - 5000.0)])
            coef, rms = B.binary_ratio_line(p)
            self.assertAlmostEqual(np.polyval(coef, 8650.0), 0.05 + 1e-5 * 3650.0, places=12)
            self.assertLess(rms, 1e-12)
            cfg = {"e01_binary_offset_yx_px": [-1.7, -1.07]}
            f, off = B.binary_for_band(cfg, {}, p, (8400.0, 8900.0))
            self.assertAlmostEqual(f, 0.05 + 1e-5 * 3650.0, places=12)
            np.testing.assert_array_equal(off, [-1.7, -1.07])
            self.assertIsNone(B.binary_for_band({}, {}, p))
            with self.assertRaises(B.BlurError):
                B.binary_for_band(cfg, {}, Path(d) / "no_existe.csv")
            with open(p, "w", newline="") as h:                     # una recta que en la banda es negativa → 0
                w = csv.writer(h)
                w.writerow(["lambda_A", "flux_ratio"])
                w.writerows([[5000.0, 0.1], [9000.0, -0.3]])
            self.assertEqual(B.binary_for_band(cfg, {}, p)[0], 0.0)


class MeasureImageTests(unittest.TestCase):
    """La medida de una exposición entera: la primaria de la imagen, el compañero ensanchado hacia ella."""

    def _imagen(self, comp, sr, st, a=3e3):
        yy, xx = np.indices((200, 200), dtype=float)
        img = 5.0 + 1e6 * (1 + ((yy - 99.2) ** 2 + (xx - 99.1) ** 2) / 2.2 ** 2) ** -2.5
        P, cP, cs = B.primary_stamp(img, (99.0, 99.0))
        mod = B.BlurModel(P, cP, B.direction_angle(np.asarray(comp) - cs))
        Yi, Xi, hm = int(round(comp[0])), int(round(comp[1])), B.FIT_HALF_PX
        img[Yi - hm:Yi + hm + 1, Xi - hm:Xi + hm + 1] += mod.image(a, comp[0], comp[1], sr, st, Yi, Xi)
        return img

    def test_recupera_el_borron_en_cualquier_direccion(self):
        for comp in ((169.6, 90.1), (40.4, 150.3), (99.2, 30.7)):
            img = self._imagen(comp, 0.5, 0.2)
            r = B.measure_image_blur(img, np.ones_like(img), companion_yx=comp, primary_yx=(99.0, 99.0))
            with self.subTest(compañero=comp):
                self.assertTrue(r["ok"])
                self.assertAlmostEqual(r["sigma_r_px"], 0.5, delta=1e-4)
                self.assertAlmostEqual(r["sigma_t_px"], 0.2, delta=1e-4)
                self.assertAlmostEqual(r["angle_rad"], B.direction_angle(np.asarray(comp)
                                                                         - np.asarray(r["primary_centroid_yx"])),
                                       places=12)


class KernelRuleTests(unittest.TestCase):
    def _fila(self, i, sr, st, ok=True):
        return dict(exposure_id=i, ok=ok, sigma_r_px=sr, sigma_t_px=st,
                    fwhm_px=B.FWHM_PER_SIGMA * np.sqrt((sr ** 2 + st ** 2) / 2))

    def test_la_regla(self):
        filas = [
            self._fila("2022-08-29_MUSE.a", 0.2, 0.4),
            self._fila("2022-08-29_MUSE.b", 0.4, 0.2),
            self._fila("2022-08-29_MUSE.c", 0.3, 0.9),
            self._fila("2022-08-29_MUSE.d", 0.1, 0.1, ok=False),       # sin ajuste fiable → noche
            self._fila("2022-08-31_MUSE.e", 0.0, 3.0),                 # FWHM > 2 → noche
            self._fila("2022-08-31_MUSE.f", 0.5, 0.0),
            self._fila("2022-08-31_MUSE.g", 0.7, 0.1),
        ]
        ids = [f["exposure_id"] for f in filas]
        K = B.choose_kernels(filas, ids)
        self.assertEqual(K.reliable, (True, True, True, False, False, True, True))
        self.assertEqual(K.night_medians_px, {"2022-08-29": (0.3, 0.4), "2022-08-31": (0.6, 0.05)})
        np.testing.assert_array_equal(K.kernels_px, [[0.2, 0.4], [0.4, 0.2], [0.3, 0.9], [0.3, 0.4], [0.6, 0.05],
                                                     [0.5, 0.0], [0.7, 0.1]])
        self.assertEqual(K.kernel("2022-08-31_MUSE.e"), (0.6, 0.05))
        qc = K.as_qc()
        self.assertEqual([e["source"] for e in qc["exposures"]].count("night_median"), 2)
        json.dumps(qc)

    def test_fwhm_en_el_umbral_es_fiable(self):
        s = 2.0 / B.FWHM_PER_SIGMA
        fila = dict(exposure_id="n1_x", ok=True, sigma_r_px=s, sigma_t_px=s, fwhm_px=2.0)
        self.assertEqual(B.choose_kernels([fila], ["n1_x"]).reliable, (True,))
        fila["fwhm_px"] = 2.0 + 1e-12
        with self.assertRaises(B.BlurError):
            B.choose_kernels([fila], ["n1_x"])

    def test_una_noche_sin_ninguna_fiable_es_error(self):
        filas = [self._fila("n1_a", 0.2, 0.2), self._fila("n2_b", 0.2, 0.2, ok=False)]
        with self.assertRaisesRegex(B.BlurError, "n2"):
            B.choose_kernels(filas, ["n1_a", "n2_b"])

    def test_las_filas_tienen_que_ser_las_de_las_exposiciones(self):
        filas = [self._fila("n1_a", 0.2, 0.2), self._fila("n1_b", 0.6, 0.6)]
        with self.assertRaises(B.BlurError):                    # una que no se usa no entra en la mediana sin avisar
            B.choose_kernels(filas, ["n1_a"])
        with self.assertRaises(B.BlurError):
            B.choose_kernels(filas[:1], ["n1_a", "n1_b"])
        with self.assertRaises(B.BlurError):
            B.choose_kernels(filas, ["n1_a", "n1_a"])
        with self.assertRaises(B.BlurError):
            B.choose_kernels(filas + filas[:1], ["n1_a", "n1_b"])
        K = B.choose_kernels(iter(filas), ["n1_b", "n1_a"])  # el orden es el de las exposiciones pedidas
        self.assertEqual(K.exposure_ids, ("n1_b", "n1_a"))
        np.testing.assert_array_equal(K.kernels_px, [[0.6, 0.6], [0.2, 0.2]])


class BandTests(unittest.TestCase):
    def test_canales_de_la_banda(self):
        w = 4750.0 + 1.25 * np.arange(3681)
        z1, z2 = B.band_channels(w, (8400.0, 8900.0))
        self.assertTrue(w[z1] >= 8400.0 > w[z1 - 1])
        self.assertTrue(w[z2 - 1] <= 8900.0 < w[z2])
        with self.assertRaises(B.BlurError):
            B.band_channels(w, (10000.0, 10100.0))


# ------------------------------------------------------------------ real
def _mide(clave):
    from astropy.io import fits

    from musepipe.io import read_json
    from musepipe.observations import resolve_observation_plan
    from musepipe.stages.stage_x01_aperture import _load_positions, stage_x01_config_from_run, stage_x01_paths
    from musepipe.stages.stage_x01_perexp import chain_window_offset

    run = RUN_DEL_PROTOTIPO[clave]
    cfg = stage_x01_config_from_run(run, project_root=raiz_proyecto())
    paths = stage_x01_paths(run, raiz_proyecto())
    st = paths["paths"].stage_dir
    obj, star, _p, qc = _load_positions(paths, cfg)
    plan = resolve_observation_plan(run, project_root=raiz_proyecto(), plan_json=st / "observation_plan.json").plan
    with fits.open(st / "stage02_xcorr_cube_stack.fits", memmap=True) as h:
        forma = h["CUBES"].shape[-2:]
    off = chain_window_offset(read_json(paths["stage01_qc_json"]), forma, plan.crop_npix)
    binaria = B.binary_for_band(cfg, qc, st / "stage_e01_psfao_params.csv")
    filas = B.measure_blur(plan, plan.exposures, companion_yx=(float(obj[0]) + off[0], float(obj[1]) + off[1]),
                           primary_yx=(float(star[0]) + off[0], float(star[1]) + off[1]), binary=binaria,
                           max_workers=4)
    return dict(run=run, off=off, binaria=binaria, filas=filas, ids=[e.exposure_id for e in plan.exposures])


@pytest.mark.external_data
@pytest.mark.slow
@requiere_datos
class RehearsalBlurTests(unittest.TestCase):
    """El borrón de los runs del ensayo contra el del prototipo y los núcleos que usó el ensayo."""

    medidas = {}

    @classmethod
    def setUpClass(cls):
        for clave in RUN_DEL_PROTOTIPO:
            cls.medidas[clave] = _mide(clave)

    def test_el_marco_es_el_del_prototipo(self):
        for clave, m in self.medidas.items():
            with self.subTest(objeto=clave):
                self.assertEqual(tuple(m["off"]), (15, 15))           # `nucleo.py`, `OFF`
        self.assertIsNone(self.medidas["12b"]["binaria"])
        self.assertIsNotNone(self.medidas["42Bb"]["binaria"])

    def test_reproduce_borron_json(self):
        claves = {"a": "amplitude", "yc": "y_px", "xc": "x_px", "sr": "sigma_r_px", "st": "sigma_t_px",
                  "fwhm": "fwhm_px", "chi2": "chi2_nu"}
        for clave, m in self.medidas.items():
            d = json.loads((BORRON / f"borron_{clave}.json").read_text())
            self.assertEqual(d["run"], m["run"])
            ref = d["bandas"]["principal"]["companero"]
            self.assertEqual([r["exp"] for r in ref], [f["exposure_id"] for f in m["filas"]])
            for r, f in zip(ref, m["filas"]):
                with self.subTest(objeto=clave, exposicion=r["exp"]):
                    self.assertEqual(bool(r["ok"]), f["ok"])
                    for k, kk in claves.items():
                        escala = max(1.0, abs(float(r[k]))) if k in ("a", "chi2") else 1.0
                        self.assertLessEqual(abs(float(r[k]) - f[kk]) / escala, TOL_REAL, k)

    def test_los_nucleos_son_los_del_ensayo(self):
        for clave, m in self.medidas.items():
            K = B.choose_kernels(m["filas"], m["ids"])
            for i in m["ids"]:
                z = np.load(ENSAYO / "salida" / f"ROXs{clave}_{i.replace(':', '')}.npz")
                with self.subTest(objeto=clave, exposicion=i):
                    np.testing.assert_allclose(K.kernel(i), z["K"], rtol=0, atol=TOL_REAL)

    def test_sin_la_exposicion_de_fuera_no_cambia_ningun_nucleo(self):
        m = self.medidas["12b"]
        K27 = B.choose_kernels(m["filas"], m["ids"])
        ids26 = [i for i in m["ids"] if i != FUERA_12B]
        self.assertEqual(len(ids26), 26)
        K26 = B.choose_kernels([f for f in m["filas"] if f["exposure_id"] != FUERA_12B], ids26)
        for i in ids26:
            with self.subTest(exposicion=i):
                self.assertEqual(K26.kernel(i), K27.kernel(i))


if __name__ == "__main__":
    unittest.main()
