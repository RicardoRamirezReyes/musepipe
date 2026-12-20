"""E4r: el rendimiento de Hα con la fuente de R (cambio 5 de la re-corrida final, 19-12).

Plan de la re-corrida final (`~/muse_sesion_20261218/plan_recorrida/PLAN.md`, § 3 fila 5; decisión 2, opción A, del
autor). Lo que se fija aquí:

* con R exacta (un run sintético donde la fuente de R ES el compañero), el rendimiento es 1 dentro de su error y no
  depende del S/N;
* la R que la etapa mide en la ventana es la de C2, al bit, y los núcleos del borrón los de C2;
* el error que lee E3 es T ⊕ q (decisión del autor, 19-12), sin el término de la PSF ±10 % de E4;
* E3 y G2 toman el rendimiento de E4r SOLO para los métodos de `h04r_apply_to_methods`, y paran sin E4r o si no pasó;
  sin el knob, el de E4 como siempre;
* con los runs del paper, las funciones reproducen el prototipo del 18-12 (`~/muse_noche_20261218_e4_nueva`): las
  inyecciones por exposición (`salida/`) y T(z) de `resultado.json` (T(5) = 0.9978 y 0.9964).
"""
import csv
import glob
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from musepipe.extraction.product import SpectrumProduct
from musepipe.stages import stage_h04r_response_injection as E4R
from musepipe.stages import stage_x01_aperture as X1
from musepipe.stages import stage_x01_perexp as PX
from musepipe.stages.stage_g2_measure_lines import _resolve_throughput, stage_g2_paths
from musepipe.stages.stage_h03_limits import compute_stage_h03_products, interpolate_throughput, stage_h03_paths
from tests._datos import raiz_proyecto
from tests.test_h03_chain import h03_physical_config

LSF = 2.5


# ------------------------------------------------------------------ knob
class KnobTests(unittest.TestCase):
    def test_absent_is_off_and_aperture_is_the_only_method(self):
        self.assertEqual(E4R.apply_to_methods({}), ())
        self.assertEqual(E4R.apply_to_methods({"h04r_apply_to_methods": []}), ())
        self.assertEqual(E4R.apply_to_methods({"h04r_apply_to_methods": ["aperture"]}), ("aperture",))

    def test_anything_else_is_an_error(self):
        for malo in ("aperture", True, ["psffit"], ["aperture", "aperture"]):
            with self.subTest(valor=malo), self.assertRaises(E4R.ResponseInjectionError):
                E4R.apply_to_methods({"h04r_apply_to_methods": malo})


# ------------------------------------------------------------------ piezas
class PiecesTests(unittest.TestCase):
    def test_the_line_has_unit_area(self):
        w = np.arange(6400.0, 6700.0, 0.05)
        self.assertAlmostEqual(float(np.sum(E4R.line_profile(w, 6563.0, 2.28)) * 0.05), 1.0, places=9)

    def test_the_window_is_contiguous_and_inclusive(self):
        w = 6290.28 + 1.25 * np.arange(600)
        k = E4R.window_slice(w, (6290.0, 6840.0))
        self.assertEqual(k.stop - k.start, 440)          # la del prototipo
        with self.assertRaises(E4R.ResponseInjectionError):
            E4R.window_slice(w, (1.0, 2.0))

    def test_the_injection_goes_where_d2_puts_the_center(self):
        wc = 6500.0 + 1.25 * np.arange(100)
        self.assertAlmostEqual(E4R.injection_center(6563.0, wc, wc), 6563.0)
        # D2 corrige el eje: lo que D2 llama 6563.0 está, en el cubo, 0.06 Å más arriba
        self.assertAlmostEqual(E4R.injection_center(6563.0, wc - 0.06, wc), 6563.06, places=10)
        with self.assertRaises(E4R.ResponseInjectionError):
            E4R.injection_center(7000.0, wc, wc)

    def test_the_center_is_the_aperture_peak_of_e1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.csv"
            p.write_text("method,template_factor,peak_wave_lsf1_A\npsffit,1.0,6560.0\naperture,2.0,6561.96\n")
            self.assertAlmostEqual(E4R.e1_line_center(p), 6561.96)
            p.write_text("method,template_factor,peak_wave_lsf1_A\npsffit,1.0,6560.0\n")
            with self.assertRaises(E4R.ResponseInjectionError):
                E4R.e1_line_center(p)
            with self.assertRaises(E4R.ResponseInjectionError):
                E4R.e1_line_center(Path(tmp) / "no.csv")

    def test_error_and_interpolation(self):
        self.assertAlmostEqual(E4R.combined_error(0.99, 0.0004, 0.045), float(np.hypot(0.0004, 0.045 * 0.99)))
        self.assertAlmostEqual(E4R.combined_error(0.99, 0.0004, -0.045), float(np.hypot(0.0004, 0.045 * 0.99)))
        filas = [{"snr": 3.0, "throughput": 0.9, "throughput_err": 0.1},
                 {"snr": 5.0, "throughput": 1.0, "throughput_err": 0.2}]
        self.assertEqual(E4R.interpolate_at(filas, 4.0), (0.95, 0.15000000000000002))
        self.assertEqual(E4R.interpolate_at(filas, 1.0), (0.9, 0.1))


def _filtro(n=440, centro=6563.0):
    w = 6290.28 + 1.25 * np.arange(n)
    return E4R.FilterReference(wave_A=w, error=np.ones(n), good=np.ones(n, bool), continuum_mask=np.ones(n, bool),
                               center_A=centro, lsf_fwhm_A=LSF)


class ThroughputMathTests(unittest.TestCase):
    """`throughput_from_injections` con inyecciones de verdad conocida."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.f = _filtro()
        self.n_exp, self.n_ctrl, n = 3, 33, self.f.wave_A.size
        self.R = 0.9 + 0.05 * np.sin(self.f.wave_A / 50.0)
        self.w = np.array([0.5, 0.3, 0.2])
        self.base = [rng.normal(0.0, 3.0, (self.n_ctrl, n)) for _ in range(self.n_exp)]
        self.levels = {1.0: [30.0, 60.0], 2.0: [40.0]}
        self.fwhm = {1.0: LSF, 2.0: 2 * LSF}

    def _per_exp(self, escala=1.0):
        out = []
        for b in self.base:
            dif = {}
            for f, flujos in self.levels.items():
                g = E4R.line_profile(self.f.wave_A, self.f.center_A, self.fwhm[f])
                for L in flujos:
                    # La línea medida lleva la R de la exposición: dividida por R, sale exacta (× escala).
                    dif[(f, L)] = np.broadcast_to(escala * L * g * self.R, b.shape).copy()
            out.append({"base": b, "dif": dif, "RB": np.broadcast_to(self.R, b.shape).copy(),
                        "RS": np.broadcast_to(1.05 * self.R, b.shape).copy()})
        return out

    def test_an_exact_line_is_recovered_at_one(self):
        banda = (self.f.wave_A >= 6547.8) & (self.f.wave_A <= 6577.8)
        res = E4R.throughput_from_injections(self._per_exp(), self.w, self.R, self.f, self.levels,
                                             line_fwhm_A=self.fwhm, band_mask=banda)
        for f, bf in res["by_factor"].items():
            for r in bf["rows"]:
                with self.subTest(factor=f, flujo=r["line_flux"]):
                    self.assertAlmostEqual(r["throughput"], 1.0, delta=1e-5)
                    self.assertLess(r["sd_between_positions"], 1e-9)       # el ruido de la base se cancela
                    self.assertAlmostEqual(r["snr"], r["line_flux"] / bf["filter_sd_without_line"])
                    self.assertEqual(r["n_positions"], self.n_ctrl)
        self.assertAlmostEqual(res["blur"]["q"], 0.05, places=12)
        np.testing.assert_allclose(res["response_blurred"], self.R, rtol=1e-14)

    def test_a_short_line_is_recovered_short(self):
        res = E4R.throughput_from_injections(self._per_exp(0.9), self.w, self.R, self.f, self.levels,
                                             line_fwhm_A=self.fwhm)
        for bf in res["by_factor"].values():
            for r in bf["rows"]:
                self.assertAlmostEqual(r["throughput"], 0.9, delta=1e-5)

    def test_no_scatter_between_positions_is_an_error(self):
        pe = self._per_exp()
        for p in pe:
            p["base"] = np.zeros_like(p["base"])
        with self.assertRaises(E4R.ResponseInjectionError):
            E4R.throughput_from_injections(pe, self.w, self.R, self.f, self.levels, line_fwhm_A=self.fwhm)


# ------------------------------------------------------------------ la etapa, sobre un run sintético
def _d2_y_e1(run_dir, centro):
    st = run_dir / "stages"
    c2 = SpectrumProduct.read(st / "spec_aperture_object.fits")
    w = np.asarray(c2.wave_A)
    cols = [fits.Column(name="wave_A", format="D", array=w),
            fits.Column(name="flux", format="D", array=np.asarray(c2.flux)),
            fits.Column(name="flux_err_stat", format="D", array=np.ones_like(w)),
            fits.Column(name="flags", format="J", array=np.zeros(w.size, int))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="SPECTRUM")]).writeto(
        st / "spec_calibrated_aperture_object.fits", overwrite=True)
    (run_dir / "tables").mkdir(exist_ok=True)
    (run_dir / "tables" / "halpha_detection_by_method.csv").write_text(
        f"method,template_factor,peak_wave_lsf1_A\naperture,1.0,{centro}\n", encoding="utf-8")


class StageTests(unittest.TestCase):
    """La etapa entera sobre el run sintético del cambio 3, con la línea en O I 8446 Å.

    E1 enmascara del continuo Hα, Hβ y O I 8446 (±15 Å): la línea tiene que caer en una de ellas, como en los datos, y
    la fuente de R necesita 8400–8900 Å, así que el run sintético se lleva a 8400–8511 Å. La fuente de R es el
    compañero (la primaria del run es el modelo y el compañero su versión borrosa): con R exacta, T tiene que ser 1.
    """

    @classmethod
    def setUpClass(cls):
        import tests.test_x01_perexp_respuesta as T3

        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        antes = T3.CRVAL3
        T3.CRVAL3 = 8400.0
        try:
            cls.run_dir, cls.obs = T3._run_con_compañero(cls.root, extra={
                "x01_perexp_response": True, "h01_lsf_fwhm_A": LSF, "h04r_window_A": [8400.0, 8512.0],
                "h04r_blur_band_A": [8431.0, 8461.0], "h04r_apply_to_methods": ["aperture"]})
        finally:
            T3.CRVAL3 = antes
        rng = np.random.default_rng(3)
        for p in sorted((cls.root / "cubes").glob("*/DATACUBE_FINAL.fits")):
            with fits.open(p, mode="update") as h:
                h["DATA"].data = (h["DATA"].data + rng.normal(0.0, 0.05, h["DATA"].data.shape)).astype(np.float32)
        X1.run_stage_x01("obj", project_root=cls.root)
        _d2_y_e1(cls.run_dir, 8446.0)
        cls.out = E4R.run_stage_h04r("obj", project_root=cls.root)
        cls.qc = cls.out["qc"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_it_passes_its_checks_and_its_r_is_that_of_c2(self):
        self.assertEqual(self.qc["status"], "pass")
        self.assertEqual(self.qc["checks"]["v1_response_is_c2"]["max_rel_diff"], 0.0)
        self.assertTrue(self.qc["checks"]["v2_kernels_are_c2"]["ok"])
        self.assertTrue(self.qc["checks"]["v3_complete"]["ok"])

    def test_with_an_exact_r_the_throughput_is_one_at_every_snr(self):
        for f, bf in self.qc["by_template_factor"].items():
            for r in bf["rows"]:
                with self.subTest(factor=f, snr=r["snr_target"]):
                    self.assertAlmostEqual(r["throughput"], 1.0, delta=3 * r["throughput_stat_err"] + 2e-4)
                    self.assertAlmostEqual(r["snr"], r["snr_target"], delta=1e-6 * r["snr_target"])

    def test_q_is_the_blur_in_the_band_and_goes_into_the_error(self):
        b = self.qc["blur"]
        self.assertAlmostEqual(b["q"], b["response_unblurred_in_band"] / b["response_blurred_in_band"] - 1.0)
        self.assertGreater(b["q"], 0.0)      # el borrón saca luz de la caja de 3 px
        for bf in self.qc["by_template_factor"].values():
            for r in bf["rows"]:
                self.assertAlmostEqual(r["throughput_err"], float(np.hypot(r["throughput_stat_err"],
                                                                             b["q"] * r["throughput"])))
        t5 = self.qc["throughput"]["per_method_at_snr5"]["aperture"]
        self.assertAlmostEqual(t5["throughput"], 1.0, delta=1e-3)

    def test_the_products_are_what_e3_reads(self):
        filas, qc = E4R.load_response_throughput(E4R.stage_h04r_paths("obj", self.root))
        self.assertEqual(qc["status"], "pass")
        self.assertEqual({float(r["template_factor"]) for r in filas}, {1.0, 2.0})
        pago = interpolate_throughput(filas, "aperture", 1.0, 4.0, response_source=True)
        self.assertEqual(pago["psf_term"], "not_applicable_response_source")
        self.assertAlmostEqual(pago["throughput"], 1.0, delta=1e-3)

    def test_the_line_is_injected_where_d2_centers_it(self):
        self.assertEqual(self.qc["line"]["center_A"], 8446.0)
        self.assertEqual(self.qc["line"]["injection_center_cube_A"], 8446.0)   # aquí D2 no movió el eje
        self.assertEqual(self.qc["line"]["lsf_fwhm_A"], LSF)

    def test_without_c2_response_without_d2_or_without_e1_it_stops(self):
        cfg = E4R.stage_h04r_config_from_run("obj", project_root=self.root)
        with self.assertRaises(E4R.ResponseInjectionError):
            E4R.compute_stage_h04r_products({**cfg, "x01_perexp_response": False})
        st = self.run_dir / "stages"
        for nombre in ("spec_calibrated_aperture_object.fits", "../tables/halpha_detection_by_method.csv"):
            p = (st / nombre).resolve()
            guardado = p.read_bytes()
            p.unlink()
            try:
                with self.subTest(falta=p.name), self.assertRaises(E4R.ResponseInjectionError):
                    E4R.compute_stage_h04r_products(cfg)
            finally:
                p.write_bytes(guardado)


# ------------------------------------------------------------------ E3 y G2 con el knob
def _e4r_falso(paths4r, *, status="pass", T=0.99, err=0.02, applies=("aperture",)):
    paths4r["paths"].ensure_base_dirs()
    with open(paths4r["table_csv"], "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=E4R.TABLE_FIELDS)
        wr.writeheader()
        for f in (1.0, 2.0):
            for snr in (3.0, 5.0):
                wr.writerow({"method": "aperture", "variant": "nominal", "template_factor": f, "snr": snr,
                             "snr_target": snr, "line_flux": 1.0, "throughput": T, "throughput_err": err,
                             "throughput_stat_err": 0.0004, "blur_q": 0.02, "throughput_mean": T,
                             "sd_between_positions": 0.002, "n_positions": 33, "source": "test"})
    paths4r["qc_json"].write_text(json.dumps({
        "status": status, "applies_to_methods": list(applies),
        "throughput": {"per_method_at_snr5": {"aperture": {"throughput": T, "err": err, "n": 20}}}}), encoding="utf-8")


def _e3_aperture(paths):
    """Las entradas de E3 de `test_h03_chain.seed_h03_inputs`, para `aperture`; E4 con un ±10 % de PSF."""

    paths["paths"].ensure_base_dirs()
    paths["stage_h01_qc_json"].write_text(json.dumps({
        "verdict": {"verdict": "non_detection"}, "criterion": {"fap_estimator": "empirical"},
        "line": {"rest_A": 6562.8, "rv_sys_kms": 0.0}, "templates": {"lsf_fwhm_A": 2.5}}), encoding="utf-8")
    paths["stage_h02_qc_json"].write_text(json.dumps({"overall": "survives"}), encoding="utf-8")
    paths["stage_h04_qc_json"].write_text(json.dumps({
        "regression_historic": {"verdict": "pass"}, "throughput": {"psf_perturbation_pct": 10.0}}), encoding="utf-8")
    np.savez(paths["h01_null_maxima_npz"], aperture_null_maxima=np.linspace(-1.0, 2.5, 120))
    with paths["halpha_detection_csv"].open("w", newline="", encoding="utf-8") as h:
        wr = csv.DictWriter(h, fieldnames=["method", "template_factor", "matched_flux", "matched_sigma", "matched_z"])
        wr.writeheader()
        wr.writerow({"method": "aperture", "template_factor": 1.0, "matched_flux": 3.0e-17,
                     "matched_sigma": 2.0e-17, "matched_z": 1.5})
        wr.writerow({"method": "aperture", "template_factor": 2.0, "matched_flux": -1.0e-17,
                     "matched_sigma": 3.0e-17, "matched_z": -1.0 / 3.0})
    with paths["injection_throughput_csv"].open("w", newline="", encoding="utf-8") as h:
        wr = csv.DictWriter(h, fieldnames=["method", "template_factor", "snr", "throughput", "throughput_err"])
        wr.writeheader()
        for f in (1.0, 2.0):
            wr.writerow({"method": "aperture", "template_factor": f, "snr": 1.0, "throughput": 0.4, "throughput_err": 0.04})
            wr.writerow({"method": "aperture", "template_factor": f, "snr": 5.0, "throughput": 0.8, "throughput_err": 0.08})


class E3WiringTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.paths = stage_h03_paths("syn", project_root=self.root)
        _e3_aperture(self.paths)
        cfg = h03_physical_config("syn", self.root)
        cfg.update({"h03_canonical_method": "aperture",
                    "h03_matched_sigma_by_method": {"aperture": {"1": 2.0e-17, "2": 3.0e-17}}})
        self.cfg = cfg
        self.p4r = E4R.stage_h04r_paths("syn", self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def _filas(self, product):
        return {r["template_factor"]: r for r in product.rows if r["row_kind"] == "method"}

    def test_without_the_knob_e3_reads_e4_as_always(self):
        _e4r_falso(self.p4r)            # aunque exista, sin el knob no se lee
        p = compute_stage_h03_products(self.cfg, self.paths)
        f1 = self._filas(p)[1.0]
        self.assertAlmostEqual(f1["f_lim_observed"], f1["f_stat_99"] / f1["throughput"])
        self.assertLess(f1["throughput"], 0.9)          # 0.4–0.8 de la tabla de E4
        self.assertIn("E4 (", p.qc["throughput_by_method_from"]["aperture"])
        self.assertIsNone(p.qc["e4r_status"])

    def test_with_the_knob_e3_reads_e4r_without_the_psf_term(self):
        _e4r_falso(self.p4r, T=0.99, err=0.02)
        p = compute_stage_h03_products({**self.cfg, "h04r_apply_to_methods": ["aperture"]}, self.paths)
        for f, fila in self._filas(p).items():
            with self.subTest(factor=f):
                self.assertAlmostEqual(fila["throughput"], 0.99)
                self.assertAlmostEqual(fila["throughput_err"], 0.02)     # sin el 10 % de PSF de E4
                self.assertAlmostEqual(fila["f_lim_observed"], fila["f_stat_99"] / 0.99)
                self.assertIn("E4r", fila["throughput_source"])
        self.assertIn("E4r", p.qc["throughput_by_method_from"]["aperture"])
        self.assertEqual(p.qc["e4r_status"], "pass")

    def test_with_the_knob_and_no_e4r_or_a_failed_one_e3_stops(self):
        cfg = {**self.cfg, "h04r_apply_to_methods": ["aperture"]}
        with self.assertRaises(E4R.ResponseInjectionError):
            compute_stage_h03_products(cfg, self.paths)
        for kw in ({"status": "fail"}, {"applies": ()}):
            _e4r_falso(self.p4r, **kw)
            with self.subTest(**{k: str(v) for k, v in kw.items()}), self.assertRaises(E4R.ResponseInjectionError):
                compute_stage_h03_products(cfg, self.paths)


class G2WiringTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.paths = stage_g2_paths("syn", project_root=self.root)
        self.paths["paths"].ensure_base_dirs()
        (self.paths["paths"].stage_dir / "stage_h04_qc.json").write_text(json.dumps(
            {"throughput": {"per_method_at_snr5": {"aperture": {"throughput": 0.978}}}}), encoding="utf-8")
        self.cfg = {"run_id": "syn", "project_root": str(self.root)}
        self.p4r = E4R.stage_h04r_paths("syn", self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_g2_follows_the_knob(self):
        self.assertEqual(_resolve_throughput(self.cfg, self.paths, "aperture"),
                         (0.978, "stage_h04_qc.per_method_at_snr5"))
        con = {**self.cfg, "h04r_apply_to_methods": ["aperture"]}
        with self.assertRaises(E4R.ResponseInjectionError):
            _resolve_throughput(con, self.paths, "aperture")
        _e4r_falso(self.p4r, T=0.9964)
        self.assertEqual(_resolve_throughput(con, self.paths, "aperture"),
                         (0.9964, "stage_h04r_qc.per_method_at_snr5"))
        # otro método sigue con E4
        self.assertEqual(_resolve_throughput(con, self.paths, "psffit")[1], "default_1.0(E4 throughput unavailable)")


# ------------------------------------------------------------------ el prototipo del 18-12, con los runs del paper
RUN_DEL_PAPER = {"ROXs12b": "ROXs12b_sin270_20261115", "ROXs42Bb": "ROXs42Bb_sinbanda_20261111"}
PROTOTIPO = Path(os.environ.get("MUSE_E4_PROTOTIPO", "~/muse_noche_20261218_e4_nueva")).expanduser()
ENSAYO = Path(os.environ.get("MUSE_ENSAYO_RECORRIDA", "~/muse_noche_20261217_ensayo")).expanduser()
LSF_PROTOTIPO = 2.2796
TOL = 1e-6


def _hay_prototipo():
    for r in RUN_DEL_PAPER.values():
        if not (raiz_proyecto() / "runs" / r / "stages" / "spec_calibrated_aperture_object.fits").exists():
            return False, f"sin el run {r} en {raiz_proyecto()}"
    if not (PROTOTIPO / "resultado.json").exists() or not (PROTOTIPO / "salida").is_dir():
        return False, f"sin {PROTOTIPO}/resultado.json (define MUSE_E4_PROTOTIPO)"
    if not (ENSAYO / "salida").is_dir():
        return False, f"sin {ENSAYO}/salida (define MUSE_ENSAYO_RECORRIDA)"
    return True, ""


_OK, _MOTIVO = _hay_prototipo()


def _filtro_del_paper(obj, cen):
    r = RUN_DEL_PAPER[obj]
    d2 = raiz_proyecto() / "runs" / r / "stages" / "spec_calibrated_aperture_object.fits"
    w = np.asarray(fits.getdata(d2, "SPECTRUM")["wave_A"], dtype=np.float64)
    k = E4R.window_slice(w, E4R.DEFAULT_WINDOW_A)
    return E4R.filter_reference_from_d2(d2, k, center_A=cen, lsf_fwhm_A=LSF_PROTOTIPO), k


@pytest.mark.external_data
@pytest.mark.slow
@unittest.skipUnless(_OK, _MOTIVO)
class PrototypeCombinationTests(unittest.TestCase):
    """De las inyecciones del prototipo (`salida/`) a T(z) de `resultado.json`, con sus pesos y su R."""

    def test_the_throughput_is_that_of_the_prototype(self):
        res = json.loads((PROTOTIPO / "resultado.json").read_text())
        for obj in RUN_DEL_PAPER:
            pesos = res[obj]["pesos"]
            usa = list(pesos)
            Z = {n: np.load(PROTOTIPO / "salida" / f"{n}.npz") for n in usa}
            z0 = Z[usa[0]]
            cen, sdref, zs = float(z0["cen"]), float(z0["sdref"]), [float(v) for v in z0["zs"]]
            filt, k = _filtro_del_paper(obj, cen)
            self.assertEqual(k.start, int(z0["i0"]))
            self.assertEqual(k.stop - k.start, 440)
            w = np.array([pesos[n] for n in usa])
            # La R de `lee.py`: la del ensayo combinada con estos pesos, mediana de las posiciones, en la ventana.
            RB = [np.load(ENSAYO / "salida" / f"{n}.npz")["RB"][:, k].astype(np.float64) for n in usa]
            R = np.nanmedian(PX.combine_weighted(RB, w), axis=0)
            levels = {1.0: [zz * sdref for zz in zs]}
            pe = [{"base": Z[n]["base"], "RB": Z[n]["RBw"], "RS": Z[n]["RBw"],
                   "dif": {(1.0, zz * sdref): Z[n][f"dif_{zz:g}"] for zz in zs}} for n in usa]
            out = E4R.throughput_from_injections(pe, w, R, filt, levels, line_fwhm_A={1.0: LSF_PROTOTIPO})
            self.assertAlmostEqual(out["by_factor"][1.0]["filter_sd_without_line"], res[obj]["sd"], places=8)
            for zz, fila in zip(zs, out["by_factor"][1.0]["rows"]):
                ref = res[obj]["T"][f"{zz:g}"] if f"{zz:g}" in res[obj]["T"] else res[obj]["T"][str(zz)]
                with self.subTest(obj=obj, z=zz):
                    self.assertAlmostEqual(fila["throughput"], ref["T"], places=12)
                    self.assertAlmostEqual(fila["throughput_mean"], ref["media"], places=12)
                    self.assertAlmostEqual(fila["throughput_stat_err"], ref["err"], places=12)
                    self.assertAlmostEqual(fila["snr"], ref["z_real"], places=9)
        self.assertAlmostEqual(res["ROXs12b"]["T"]["5.0"]["T"], 0.9978, places=4)
        self.assertAlmostEqual(res["ROXs42Bb"]["T"]["5.0"]["T"], 0.9964, places=4)


@pytest.mark.external_data
@pytest.mark.slow
@unittest.skipUnless(_OK, _MOTIVO)
class PrototypeInjectionTests(unittest.TestCase):
    """`inject_exposure` contra `salida/` del prototipo: una exposición de cada objeto, con su centro y sus niveles."""

    @classmethod
    def setUpClass(cls):
        from musepipe.io import read_json
        from musepipe.stages.stage_e01_perobs import load_aligned_exposure
        from musepipe.stages.stage_e01b_perobs_subtract import models_by_exposure
        from tests.test_x01_perexp_respuesta import _clave, _prepara

        cls.medidas = {}
        for obj in RUN_DEL_PAPER:
            cfg, paths, obs, geo, prep = _prepara(obj)
            e = obs.exposures[0]
            z = np.load(PROTOTIPO / "salida" / f"{obj}_{_clave(e.exposure_id)}.npz")
            modelos = models_by_exposure(read_json(paths["paths"].stage_dir / "psf_model_mixture.json"))
            cubo, _s, wave = load_aligned_exposure(e, obs.plan)
            k = E4R.window_slice(wave, E4R.DEFAULT_WINDOW_A)
            cen, sdref = float(z["cen"]), float(z["sdref"])
            levels = {1.0: [float(zz) * sdref for zz in z["zs"]]}
            caja = next(a for a in cfg["x01_apertures"] if a.get("name", "") == "box3" or a.get("size") == 3)
            out = E4R.inject_exposure(prep, cubo, wave, modelos[e.exposure_id], e.exposure_id, geo, aperture=caja,
                                      window=k, levels=levels, line_fwhm_A={1.0: LSF_PROTOTIPO},
                                      injection_center_A=cen,
                                      annulus_bkg_px=cfg.get("x01_annulus_bkg_px", [8.0, 14.0, 30.0]),
                                      aperture_correction=cfg.get("x01_aperture_correction", "auto"))
            cls.medidas[obj] = (z, out, k, levels)

    def test_base_lines_and_response_are_those_of_the_prototype(self):
        for obj, (z, out, k, levels) in self.medidas.items():
            self.assertEqual(k.start, int(z["i0"]))
            escala = float(np.nanmax(np.abs(z["base"])))
            with self.subTest(obj=obj, que="base"):
                self.assertLessEqual(float(np.max(np.abs(out["base"] - z["base"]))) / escala, TOL)
            for zz, L in zip(z["zs"], levels[1.0]):
                ref = z[f"dif_{float(zz):g}"]
                with self.subTest(obj=obj, z=float(zz)):
                    self.assertLessEqual(float(np.max(np.abs(out["dif"][(1.0, L)] - ref)) / np.max(np.abs(ref))), TOL)
            with self.subTest(obj=obj, que="R"):
                rb = z["RBw"]
                np.testing.assert_array_equal(np.isnan(out["RB"]), np.isnan(rb))
                self.assertLessEqual(float(np.nanmax(np.abs(out["RB"] - rb))), TOL)


if __name__ == "__main__":
    unittest.main()
