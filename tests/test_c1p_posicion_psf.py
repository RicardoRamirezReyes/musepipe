"""C1p, la posición del compañero con la PSF de MUSE (cambio 7 de la re-corrida final).

Sintéticos: el resolvedor `companion_position_from` (`musepipe/positions.py`); la plantilla; el ajuste recupera una
posición subpíxel conocida; el documento es la copia del QC de B3 con el compañero cambiado; los límites paran; cada
lector posterior a C1 lee B3 sin el knob y C1p con él; ninguna etapa posterior a C1 lee el QC de B3 sin pasar por el
resolvedor; el registro. Reales (`external_data`, `slow`): en los dos runs del paper, la etapa reproduce al bit la
variante P4 del prototipo del 25-11 (`~/muse_sesion_20261125/posicion_psf/posicion.json`), sin escribir nada.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from musepipe import positions as POS
from musepipe import stage_registry
from musepipe.stages import stage_c1p_psf_position as C1P
from musepipe.stages import stage_h01b_fovmap as E1B
from musepipe.stages import stage_h02_artifacts as E2
from musepipe.stages import stage_h04_injection as E4
from musepipe.stages import stage_x01_aperture as X1
from musepipe.stages import stage_x03_psffit as X3
from musepipe.stages import stage_x06_perexp as X6
from tests._datos import raiz_proyecto

REPO = Path(__file__).resolve().parents[1]
B3_YX = (85.0, 131.0)
PSF_YX = (85.02, 130.99)
STAR_YX = (100.0, 100.0)


def _gauss_model(sigma=1.2):
    """Sustituye a `psf.evaluate_psf_model`: una gaussiana circular, sin depender de λ."""

    def ev(_doc, _w, dy, dx):
        return np.exp(-0.5 * (np.asarray(dy) ** 2 + np.asarray(dx) ** 2) / sigma**2)
    return ev


def _b3_doc(comp_yx=B3_YX):
    return {
        "stage": "stage01c_localize", "run_id": "syn", "input_cube": "x.fits", "pixel_scale_arcsec": 0.0252,
        "primary": {"pos_yx": list(STAR_YX), "err_px": 0.01},
        "companion": {"pos_yx": list(comp_yx), "pos_xy": [comp_yx[1], comp_yx[0]], "err_px": 0.03,
                      "snr_detection": 50.0, "band_used_A": [8800.0, 9350.0], "predicted_pos_yx": [85.2, 131.3]},
        "field_source": None, "astrometry": {"sep_arcsec": 0.8}, "chromatic": {"chromatic_centroid_needed": False},
        "psf": {"fwhm_px": 3.0}, "cube_shape": [200, 200], "open_issues": [], "figures": {},
        "frame_shape": [200, 200],
    }


def _stage_dir(tmp, *, psf=True):
    st = Path(tmp) / "stages"
    st.mkdir(parents=True, exist_ok=True)
    (st / POS.B3_QC_NAME).write_text(json.dumps(_b3_doc()))
    if psf:
        d = _b3_doc(PSF_YX)
        d["stage"] = C1P.STAGE
        (st / POS.PSF_QC_NAME).write_text(json.dumps(d))
    return st


PSF = {POS.KNOB: "psf"}


class ResolverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.st = _stage_dir(self._tmp.name)
        self.b3 = self.st / POS.B3_QC_NAME

    def tearDown(self):
        self._tmp.cleanup()

    def test_without_the_knob_it_is_b3_as_given(self):
        self.assertEqual(POS.positions_qc_path(self.b3, {}), self.b3)
        self.assertEqual(POS.positions_qc_path(self.b3, None), self.b3)
        self.assertEqual(POS.positions_qc_path(self.b3, {POS.KNOB: "b3"}), self.b3)

    def test_psf_is_the_c1p_document_and_idempotent(self):
        p = POS.positions_qc_path(self.b3, PSF)
        self.assertEqual(p, self.st / POS.PSF_QC_NAME)
        self.assertEqual(POS.positions_qc_path(p, PSF), p)

    def test_psf_without_the_document_stops(self):
        (self.st / POS.PSF_QC_NAME).unlink()
        with self.assertRaises(FileNotFoundError):
            POS.positions_qc_path(self.b3, PSF)

    def test_unknown_value_stops(self):
        with self.assertRaises(POS.PositionSourceError):
            POS.positions_qc_path(self.b3, {POS.KNOB: "gauss"})

    def test_explicit_knob_wins_with_b3_and_is_ambiguous_with_psf(self):
        otro = self.st / "otro.json"
        self.assertEqual(POS.positions_qc_path(self.b3, {}, explicit=str(otro)), otro)
        with self.assertRaises(POS.PositionSourceError):
            POS.positions_qc_path(self.b3, PSF, explicit=str(otro))


def _template(sigma=1.2):
    with mock.patch.object(C1P.P, "evaluate_psf_model", _gauss_model(sigma)):
        return C1P.psf_template({"form": "syn"}, [8800.0, 9350.0])


class TemplateAndFitTests(unittest.TestCase):
    def test_template_is_normalized_per_pixel(self):
        T = _template()
        self.assertAlmostEqual(float(T.image.sum() * T.step_px**2), 1.0, places=9)
        self.assertEqual(T.wavelengths_A, tuple(np.arange(8825.0, 9350.0, 50.0)))
        self.assertAlmostEqual(float(T.evaluate([0.0], [0.0])[0]), 1 / (2 * np.pi * 1.2**2), places=6)

    def test_empty_band_stops(self):
        with self.assertRaises(C1P.PsfPositionError):
            C1P.psf_template({"form": "syn"}, [9000.0, 9000.0])

    def _image(self, y0, x0, *, bg=3.0, amp=500.0, gradient=(0.0, 0.0), noise=0.0, seed=1):
        T = _template()
        yy, xx = np.mgrid[0:60, 0:60].astype(float)
        img = bg + amp * T.evaluate(yy - y0, xx - x0) + gradient[0] * (yy - 30) + gradient[1] * (xx - 30)
        if noise:
            img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
        return img, T

    def test_a_known_subpixel_position_is_recovered(self):
        img, T = self._image(30.37, 29.81)
        f = C1P.fit_psf_position(img, (30.1, 30.05), T)
        self.assertTrue(f["success"])
        self.assertAlmostEqual(f["y"], 30.37, places=6)
        self.assertAlmostEqual(f["x"], 29.81, places=6)
        self.assertEqual(f["n_pixels"], 81)

    def test_with_noise_it_is_inside_its_error(self):
        img, T = self._image(30.37, 29.81, noise=0.5)
        f = C1P.fit_psf_position(img, (30.0, 30.0), T)
        self.assertLess(abs(f["y"] - 30.37), 4 * f["ey"])
        self.assertLess(abs(f["x"] - 29.81), 4 * f["ex"])
        self.assertGreater(f["ey"], 0)

    def test_plane_background_takes_a_gradient(self):
        img, T = self._image(30.2, 29.9, gradient=(0.4, -0.3))
        f = C1P.fit_psf_position(img, (30.0, 30.0), T, background="plane")
        self.assertAlmostEqual(f["y"], 30.2, places=6)
        np.testing.assert_allclose(f["background_gradient_yx"], [0.4, -0.3], atol=1e-6)

    def test_bad_inputs_stop(self):
        img, T = self._image(30.0, 30.0)
        with self.assertRaises(C1P.PsfPositionError):
            C1P.fit_psf_position(img, (2.0, 30.0), T)                    # el sello se sale
        with self.assertRaises(C1P.PsfPositionError):
            C1P.fit_psf_position(img, (30.0, 30.0), T, background="tilt")

    def test_flux_effect_is_zero_without_a_shift(self):
        e = C1P.flux_effect(_template(), (0.0, 0.0))
        self.assertAlmostEqual(e["psffit_pct"], 0.0, places=9)
        self.assertAlmostEqual(e["box3x3_pct"], 0.0, places=9)
        e = C1P.flux_effect(_template(), (0.05, 0.0))
        self.assertLess(e["box3x3_pct"], 0.0)


class DocumentTests(unittest.TestCase):
    """`compute_stage_c1p` con la imagen ya hecha: la copia de B3 con el compañero de la PSF."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.st = _stage_dir(self._tmp.name, psf=False)
        (self.st / "psf_model.json").write_text(json.dumps({"form": "syn"}))
        self.paths = {"b3_qc_json": self.st / POS.B3_QC_NAME, "psf_model_json": self.st / "psf_model.json",
                      "qc_json": self.st / POS.PSF_QC_NAME}
        self.cfg = {"c1p_stamp_half_size_px": 4, "c1p_background": "constant", "c1p_max_shift_px": 0.5}
        T = _template()
        yy, xx = np.mgrid[0:200, 0:200].astype(float)
        self.truth = (85.04, 130.97)
        self.residual = 2.0 + 800.0 * T.evaluate(yy - self.truth[0], xx - self.truth[1])
        self.info = {"band_A": [8800.0, 9350.0], "anchor": {"delta_px": 0.0}}

    def tearDown(self):
        self._tmp.cleanup()

    def _doc(self, **cfg):
        with mock.patch.object(C1P.P, "evaluate_psf_model", _gauss_model()):
            return C1P.compute_stage_c1p({**self.cfg, **cfg}, self.paths, residual=self.residual,
                                         start_yx=B3_YX, image_info=self.info)

    def test_it_is_b3_with_the_companion_moved(self):
        doc = self._doc()
        b3 = _b3_doc()
        self.assertEqual(set(doc) - set(b3), {"position_refinement", "status", "b3_stage"})
        for k in set(b3) - {"companion", "stage"}:
            self.assertEqual(doc[k], b3[k], k)
        c = doc["companion"]
        np.testing.assert_allclose(c["pos_yx"], self.truth, atol=1e-6)
        self.assertEqual(c["pos_xy"], [c["pos_yx"][1], c["pos_yx"][0]])
        self.assertEqual(c["pos_yx_b3"], list(B3_YX))
        self.assertEqual(c["err_px_b3"], 0.03)
        for k in ("snr_detection", "band_used_A", "predicted_pos_yx"):
            self.assertEqual(c[k], b3["companion"][k])
        r = doc["position_refinement"]
        self.assertAlmostEqual(r["delta_vs_b3"]["d_px"], float(np.hypot(0.04, -0.03)), places=6)
        self.assertEqual(r["fit"]["stamp_half_size_px"], 4)
        self.assertEqual(doc["status"], "pass")
        self.assertEqual(doc["stage"], C1P.STAGE)

    def test_writing_puts_it_where_the_resolver_looks(self):
        C1P.write_stage_c1p(self._doc(), self.paths)
        p = POS.positions_qc_path(self.st / POS.B3_QC_NAME, PSF)
        self.assertEqual(json.loads(p.read_text())["stage"], C1P.STAGE)

    def test_too_far_from_b3_stops(self):
        with self.assertRaises(C1P.PsfPositionError):
            self._doc(c1p_max_shift_px=0.01)

    def test_a_broken_anchor_stops(self):
        malo = {"band_A": [8800.0, 9350.0], "anchor": {"delta_px": 1e-3, "b3_redetected_yx": [85.001, 131.0],
                                                     "b3_qc_yx": list(B3_YX)}}
        with mock.patch.object(C1P, "b3_residual_image", return_value=(self.residual, B3_YX, malo)), \
                mock.patch.object(C1P.P, "evaluate_psf_model", _gauss_model()):
            with self.assertRaises(C1P.PsfPositionError):
                C1P.compute_stage_c1p(self.cfg, self.paths)


class ReaderTests(unittest.TestCase):
    """Cada lector posterior a C1: B3 sin el knob, C1p con él."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.st = _stage_dir(self._tmp.name)
        self.paths = {"stage01c_qc_json": self.st / POS.B3_QC_NAME}

    def tearDown(self):
        self._tmp.cleanup()

    def test_c2_loader(self):
        obj, star, path, _qc = X1._load_positions(self.paths, {})
        self.assertEqual(obj, B3_YX)
        self.assertEqual(path, self.st / POS.B3_QC_NAME)
        obj, star, path, _qc = X1._load_positions(self.paths, PSF)
        self.assertEqual(obj, PSF_YX)
        self.assertEqual(star, STAR_YX)
        self.assertEqual(path, self.st / POS.PSF_QC_NAME)
        with self.assertRaises(POS.PositionSourceError):
            X1._load_positions(self.paths, {**PSF, "x01_positions_qc": str(self.st / POS.B3_QC_NAME)})

    def test_c4_passes_the_resolved_document(self):
        visto = {}

        def espia(paths, cfg):
            visto["path"] = paths["stage01c_qc_json"]
            raise RuntimeError("alto")
        cfg = {"run_id": "syn", "project_root": self._tmp.name}
        for extra, esperado in (({}, POS.B3_QC_NAME), (PSF, POS.PSF_QC_NAME)):
            with mock.patch.object(X3, "stage_x03_paths", return_value=dict(self.paths)), \
                    mock.patch.object(X3, "_load_positions", espia):
                with self.assertRaisesRegex(RuntimeError, "alto"):
                    X3.compute_stage_x03_products({**cfg, **extra})
            self.assertEqual(Path(visto["path"]).name, esperado)

    def test_c7_and_e4b_positions(self):
        plan = SimpleNamespace(crop_npix=200)
        _s, comp, _f = X6._positions(self.paths, plan)        # la ventana suma y resta 100 px: 1e-12
        np.testing.assert_allclose(comp, B3_YX, rtol=0, atol=1e-12)
        _s, comp, _f = X6._positions(self.paths, plan, PSF)
        np.testing.assert_allclose(comp, PSF_YX, rtol=0, atol=1e-12)

    def test_e4_grid(self):
        for cfg, esperado in (({}, B3_YX), (PSF, PSF_YX)):
            real = E4.resolve_h04_positions({"h04_n_control_positions": 3, **cfg}, self.paths)[0]
            self.assertEqual((real["y"], real["x"]), esperado)

    def test_e1b_positions(self):
        self.assertEqual(E1B._positions(self.paths, {})[1], B3_YX)
        self.assertEqual(E1B._positions(self.paths, PSF)[1], PSF_YX)

    def test_e2_stops_instead_of_leaving_t2_unavailable(self):
        (self.st / POS.PSF_QC_NAME).unlink()
        with self.assertRaises(FileNotFoundError):
            E2._compute_t2_from_files(self.paths, PSF, 6563.0)
        out = E2._compute_t2_from_files(self.paths, {}, 6563.0)       # sin el knob, lo de siempre
        self.assertEqual(out["status"], "unavailable")


#: Las que leen el QC de B3 sin el resolvedor, a propósito (spec C1p § 4).
LECTURAS_PERMITIDAS = {
    "stage01c_localize.py",          # B3 mismo
    "stage_e01_psf.py", "stage_e01_psfao.py",          # C1: C1p depende de C1
    "stage_g4_classify.py",          # astrometría y S/N de la detección de B3
    "stage_h03_limits.py",           # la separación (astrometría de B3)
    "stage_x11_calibrate.py",        # diagnóstico de halo de D2 (solo recibe la carpeta)
}


class NoDirectReadTests(unittest.TestCase):
    def test_after_c1_every_stage_reads_through_the_resolver(self):
        malas = []
        for f in sorted((REPO / "musepipe" / "stages").glob("*.py")):
            if f.name in LECTURAS_PERMITIDAS:
                continue
            for n, linea in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                usa = re.search(r'stage01c_qc_json"\]|stage01c_qc_json"\)|"stage01c_qc\.json"', linea)
                definicion = re.search(r'"stage01c_qc_json":', linea)
                if usa and not definicion and "positions_qc_path(" not in linea:
                    malas.append(f"{f.name}:{n}: {linea.strip()}")
        # C4 deja en su QC la ruta ya resuelta (la reasigna en `paths` antes de leer).
        malas = [m for m in malas if not m.startswith("stage_x03_psffit.py") or '"positions": {"from"' not in m]
        self.assertEqual(malas, [])


class RegistryTests(unittest.TestCase):
    def test_c1p_is_registered_between_c1_and_c1b(self):
        ids = [s.id for s in stage_registry.STAGES]
        self.assertEqual(ids[ids.index("C1") + 1], "C1p")
        self.assertEqual(ids[ids.index("C1p") + 1], "C1b")
        s = stage_registry.STAGES[ids.index("C1p")]
        self.assertEqual(s.qc, "stages/" + POS.PSF_QC_NAME)
        self.assertTrue(s.qc_optional)


PROTOTIPO = Path.home() / "muse_sesion_20261125" / "posicion_psf" / "posicion.json"
RUNS_DEL_PAPER = ("ROXs42Bb_sinbanda_20261111", "ROXs12b_sin270_20261115")


def _hay_prototipo():
    if not PROTOTIPO.exists():
        return False, f"falta {PROTOTIPO}"
    for run in RUNS_DEL_PAPER:
        st = raiz_proyecto() / "runs" / run / "stages"
        for f in ("stage01c_qc.json", "psf_model.json", "stage02_xcorr_cube_stack.fits"):
            if not (st / f).exists():
                return False, f"falta {st / f}"
    return True, ""


_OK, _MOTIVO = _hay_prototipo()


@pytest.mark.external_data
@pytest.mark.slow
@unittest.skipUnless(_OK, _MOTIVO)
class PrototypeTests(unittest.TestCase):
    """En los runs del paper, la variante P4 del prototipo, al bit; sin escribir nada."""

    def test_reproduces_p4_in_both_paper_runs(self):
        proto = json.loads(PROTOTIPO.read_text())
        root = raiz_proyecto()
        for run in RUNS_DEL_PAPER:
            with self.subTest(run=run):
                cfg = C1P.stage_c1p_config_from_run(run, project_root=root)
                paths = C1P.stage_c1p_paths(run, project_root=root)
                antes = {p: p.stat().st_mtime_ns for p in paths["paths"].stage_dir.iterdir()}
                with mock.patch.object(C1P, "write_json", side_effect=AssertionError("no escribe")):
                    doc = C1P.compute_stage_c1p(cfg, paths)
                r, p4 = doc["position_refinement"], proto[run]["ajustes"]["P4"]
                self.assertEqual(r["image"]["anchor"]["delta_px"], 0.0)
                for k in ("y", "x", "ey", "ex", "chi2_red_rel", "n"):
                    self.assertEqual(r["fit"][k if k != "n" else "n_pixels"], p4[k], k)
                self.assertEqual(r["flux_effect_pct"]["psffit_pct"], p4["psffit_pct"])
                self.assertEqual(r["flux_effect_pct"]["box3x3_pct"], p4["caja3x3_pct"])
                self.assertEqual(doc["companion"]["pos_yx_b3"], proto[run]["pos_b3_yx"])
                self.assertLess(r["delta_vs_b3"]["d_px"], 0.023)
                self.assertEqual({p: p.stat().st_mtime_ns for p in paths["paths"].stage_dir.iterdir()}, antes)


if __name__ == "__main__":
    unittest.main()
