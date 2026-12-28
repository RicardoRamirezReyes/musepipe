"""Cambio 18 de la re-corrida final: la primaria que coloca la fuente de R, medida como C1p mide al compañero
(`x01_perexp_response_center = "companion_fit"`; `musepipe/response.py`, `stage_x01_perexp.prepare_response`).

Lo que se fija aquí:

* **El ajuste.** `fitted_primary_center` devuelve el centro verdadero de una primaria que es el modelo, y con deriva en λ
  el de la banda pedida, no el de todo el rango; lejos de B3 o sin canales, para.
* **La etapa.** Con la estrella y el compañero derivando juntos y la posición del compañero medida en una banda roja, R
  con `companion_fit` devuelve el flujo verdadero del compañero; con el centroide de siempre, no. Sin la clave o con
  `"centroid"`, el producto y el QC son los de antes.
* **Las condiciones.** Pide la posición de C1p y el mismo modelo de PSF que usó C1p; otro valor de la clave es un error.
* **Real.** En los dos runs finales del 19-12, los centros son los de la prueba del 23-12 (`arreglo_r`, variante A2).
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from musepipe import blur as B
from musepipe import response as RS
from musepipe.extraction.product import SpectrumProduct
from musepipe.io import read_json
from musepipe.psf import evaluate_psf_model
from musepipe.stages import stage_x01_aperture as X1
from musepipe.stages import stage_x01_perexp as PX
from musepipe.stages.stage_e01_perobs import load_aligned_exposure
from tests._datos import raiz_proyecto
from test_x01_perexp_respuesta import (CHAIN, CROP, CRVAL3, DCOMP, F_COMP, F_PRIM, MODELO, NZ, _compañero,
                                       _run_con_compañero)

#: Deriva de la escena en x a lo largo del cubo sintético (px, de punta a punta) y banda en que se mide al compañero.
DERIVA = 0.8
WAVE = CRVAL3 + 1.25 * np.arange(NZ)
BANDA = (float(WAVE[-40]), float(WAVE[-1]))
AJUSTE = {"band_A": BANDA, "stamp_half_size": 4, "background": "constant"}
#: Centro (y, x) de la primaria en el marco de la cadena con el ajuste de C1p en 8800–9350 Å: `~/muse_sesion_20261223/
#: arreglo_r/<obj>_humo.json`, `centro_A2` (23-12, sobre los runs finales del 19-12).
CENTRO_A2 = {"ROXs12b_final_20261219": (85.05570441, 85.41817933), "ROXs42Bb_final_20261219": (85.0419, 85.4113)}


def _deriva():
    return DERIVA * (np.arange(NZ) / (NZ - 1) - 0.5)


def _estrella(centro, n=81, modelo=MODELO):
    """La primaria = el modelo en `centro` (y, x fijo; x + deriva en cada canal)."""

    yy, xx = np.indices((n, n), dtype=float)
    return np.stack([F_PRIM * evaluate_psf_model(modelo, float(w), yy - centro[0], xx - centro[1] - d)
                     for w, d in zip(WAVE, _deriva())])


class FittedCenterTests(unittest.TestCase):
    def test_the_centre_is_the_one_of_the_band_asked_for(self):
        st = _estrella((40.31, 39.87))
        for banda in (BANDA, (float(WAVE[0]), float(WAVE[39]))):
            k = (WAVE >= banda[0]) & (WAVE <= banda[1])
            c, info = RS.fitted_primary_center(st, WAVE, (85.0, 85.0), (85, 85), MODELO, **{**AJUSTE, "band_A": banda})
            with self.subTest(banda=banda):
                np.testing.assert_allclose(c, [85.31, 84.87 + _deriva()[k].mean()], atol=0.01)
                self.assertEqual(info["band_A"], list(banda))
                self.assertLess(max(info["ey_px"], info["ex_px"]), 0.05)

    def test_the_reference_takes_the_centre_given_and_its_norm_goes_around_it(self):
        st = _estrella((40.0, 40.0))
        c = np.array([85.25, 85.5])
        ref = RS.primary_reference(st, WAVE, (85.0, 85.0), (85, 85), 10.0, center_yx=c)
        np.testing.assert_allclose(ref.frac0_yx, [0.25, 0.5], rtol=0, atol=1e-12)
        yy, xx = np.indices((81, 81), dtype=float)
        dentro = np.hypot(yy - 40.25, xx - 40.5) <= 10.0
        np.testing.assert_allclose(ref.norm, st[:, dentro].sum(axis=1), rtol=1e-12)

    def test_far_from_b3_or_without_channels_it_stops(self):
        st = _estrella((40.0, 40.0))
        with self.assertRaisesRegex(RS.ResponseError, "de la de B3"):
            RS.fitted_primary_center(st, WAVE, (87.0, 85.0), (85, 85), MODELO, **AJUSTE)
        with self.assertRaisesRegex(RS.ResponseError, "no se puede ajustar"):
            RS.fitted_primary_center(st, WAVE, (85.0, 85.0), (85, 85), MODELO, **{**AJUSTE, "band_A": (9000.0, 9100.0)})


def _run_con_deriva(root, extra=None, dcomp=DCOMP):
    """El run sintético del cambio 3, con la estrella y el compañero derivando juntos en x, y un documento de C1p."""

    run, obs = _run_con_compañero(root, extra={"companion_position_from": "psf", "x01_perexp_response": True,
                                               **(extra or {})}, dcomp=dcomp)
    st = run / "stages"
    angle = B.direction_angle(dcomp)
    for e, s in zip(obs.exposures, [(56.0, 56.0), (55.0, 57.0), (57.0, 55.0)]):
        with fits.open(e.file, mode="update") as h:
            forma = h["DATA"].data.shape[1:]
            yy, xx = np.indices(forma, dtype=float)
            escena = [F_PRIM * evaluate_psf_model(MODELO, float(w), yy - s[0], xx - s[1] - d)
                      + _compañero(forma, (s[0] + dcomp[0], s[1] + dcomp[1] + d), [w], angle)[0]
                      for w, d in zip(WAVE, _deriva())]
            h["DATA"].data = np.asarray(escena, dtype=np.float32)
    off = CROP // 2 - CHAIN // 2
    comb = np.mean([load_aligned_exposure(e, obs.plan)[0] for e in obs.exposures], axis=0)
    with fits.open(st / "stage02_xcorr_cube_stack.fits", mode="update") as h:
        h["CUBES"].data = comb[None, :, off:off + CHAIN, off:off + CHAIN].astype(np.float32)
    # Lo que C1p escribiría: la posición del compañero en BANDA.
    doc = json.loads((st / "stage01c_qc.json").read_text(encoding="utf-8"))
    k = (WAVE >= BANDA[0]) & (WAVE <= BANDA[1])
    doc["companion"]["pos_yx"][1] += float(_deriva()[k].mean())
    doc["position_refinement"] = {
        "inputs": {"psf_model_sha256": hashlib.sha256((st / "psf_model.json").read_bytes()).hexdigest()},
        "image": {"band_A": list(BANDA)}, "fit": {"stamp_half_size_px": 4, "background": "constant"}}
    (st / "stage_c1p_psf_position_qc.json").write_text(json.dumps(doc), encoding="utf-8")
    return run


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.st = _run_con_deriva(cls.root) / "stages"

        def corre(**extra):
            out = X1.run_stage_x01("obj", project_root=cls.root, overrides=extra or None)
            return (out["qc"]["extraction"]["response_division"],
                    SpectrumProduct.read(cls.st / "spec_aperture_object.fits").flux)

        cls.sin = corre()
        cls.centroide = corre(x01_perexp_response_center="centroid")
        cls.ajuste = corre(x01_perexp_response_center="companion_fit")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_with_the_drift_only_the_companion_fit_gives_the_true_flux(self):
        e_ajuste = float(np.max(np.abs(self.ajuste[1] / F_COMP - 1.0)))
        e_centroide = float(np.max(np.abs(self.centroide[1] / F_COMP - 1.0)))
        self.assertLessEqual(e_ajuste, 0.01)
        self.assertGreater(e_centroide, 3.0 * e_ajuste)

    def test_the_source_keeps_the_true_separation(self):
        # Separación de la fuente = posición del compañero − centro usado de la primaria.
        comp = np.asarray(read_json(self.st / "stage_c1p_psf_position_qc.json")["companion"]["pos_yx"])
        ic = CHAIN // 2

        def sep(rd):
            return comp - ic - np.asarray(rd["primary_reference"]["centroid_minus_integer_pixel_yx"])

        np.testing.assert_allclose(sep(self.ajuste[0]), DCOMP, atol=0.02)
        self.assertGreater(abs(sep(self.centroide[0])[1] - DCOMP[1]), 0.15)

    def test_the_qc_says_which_centre_was_used(self):
        pr = self.ajuste[0]["primary_reference"]
        self.assertEqual(pr["center"]["method"], "companion_fit")
        self.assertEqual(pr["center"]["band_A"], list(BANDA))
        self.assertNotIn("centroid_bands_A", pr)

    def test_without_the_key_it_is_the_centroid_as_before(self):
        np.testing.assert_array_equal(self.sin[1], self.centroide[1])
        self.assertEqual(self.sin[0]["primary_reference"], self.centroide[0]["primary_reference"])
        self.assertEqual(self.sin[0]["primary_reference"]["centroid_bands_A"], [[6300.0, 9350.0]])
        self.assertNotIn("center", self.sin[0]["primary_reference"])


class ConditionTests(unittest.TestCase):
    def test_the_key_has_two_values(self):
        self.assertEqual(PX.response_center_method({}), "centroid")
        self.assertEqual(PX.response_center_method({"x01_perexp_response_center": "companion_fit"}), "companion_fit")
        with self.assertRaisesRegex(PX.PerExposureExtractionError, "x01_perexp_response_center"):
            PX.response_center_method({"x01_perexp_response_center": "psf"})

    def test_it_needs_the_position_of_c1p_and_its_psf_model(self):
        with tempfile.TemporaryDirectory() as d:
            psf = Path(d) / "psf_model.json"
            psf.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(PX.PerExposureExtractionError, "companion_position_from"):
                PX._companion_fit_settings({"companion": {"pos_yx": [1.0, 2.0]}}, psf)
            doc = {"position_refinement": {"inputs": {"psf_model_sha256": "0" * 64}, "image": {"band_A": [1.0, 2.0]},
                                           "fit": {"stamp_half_size_px": 4, "background": "constant"}}}
            with self.assertRaisesRegex(PX.PerExposureExtractionError, "corre C1p otra vez"):
                PX._companion_fit_settings(doc, psf)
            doc["position_refinement"]["inputs"]["psf_model_sha256"] = hashlib.sha256(b"{}").hexdigest()
            self.assertEqual(PX._companion_fit_settings(doc, psf),
                             {"band_A": [1.0, 2.0], "stamp_half_size": 4, "background": "constant"})


@pytest.mark.external_data
class RealRunsTests(unittest.TestCase):
    """Los dos runs finales del 19-12: el centro que usaría R con la clave (solo lee)."""

    def test_the_centres_are_those_of_the_test_of_23_december(self):
        from musepipe.stages.stage_e01_psf import binary_offset_px

        for run, esperado in CENTRO_A2.items():
            st = raiz_proyecto() / "runs" / run / "stages"
            if not (st / "stage_c1p_psf_position_qc.json").exists():
                self.skipTest(f"sin {st} (define MUSE_PROJECT_ROOT)")
            with self.subTest(run=run):
                q = read_json(st / "stage_c1p_psf_position_qc.json")
                cfg = read_json(st.parent / "config" / "config.json")["config"]
                ajuste = PX._companion_fit_settings(q, st / "psf_model.json")
                off = binary_offset_px(cfg, q)
                binaria = {} if off is None else {
                    "binary_ratio_coef": tuple(B.binary_ratio_line(st / "stage_e01_psfao_params.csv")[0]),
                    "binary_offset_yx": tuple(off)}
                star = np.asarray(q["primary"]["pos_yx"])
                ic = np.round(star).astype(int)
                with fits.open(st / "stage02_xcorr_cube_stack.fits", memmap=True) as h:
                    wave = np.asarray(h["WAVELENGTH"].data, dtype=float)
                    k = np.flatnonzero((wave >= ajuste["band_A"][0]) & (wave <= ajuste["band_A"][1]))
                    k = slice(int(k[0]), int(k[-1]) + 1)
                    stamps = RS.clean_primary_stamps(
                        h["CUBES"].data[0, k], wave[k], tuple(ic), star - ic + RS.STAMP_HALF_PX,
                        RS.StampCleaning(field_offset_yx=RS.field_source_offset(q), **binaria))
                c, _info = RS.fitted_primary_center(stamps, wave[k], star, ic, read_json(st / "psf_model.json"), **ajuste)
                np.testing.assert_allclose(c, esperado, rtol=0, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
