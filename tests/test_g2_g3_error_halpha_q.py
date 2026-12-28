"""El error del throughput de E4r (T ⊕ q) en el flujo de Hα de G2 y en el L_acc y el Ṁ de G3 (cambio 9 de la re-corrida
final; autor, 20-12: «q de E4r en G2 y G3»).

Sintéticos: el error total de Hα; de dónde sale el error del throughput (solo E4r); el término del flujo en el Monte
Carlo de Ṁ no cambia los sorteos de siempre; G3 entero sin el bloque de G2 (al bit) y con él (L_acc con su error
estadístico y sistemático, Ṁ más ancho, el QC lo dice); una tabla y un QC de G2 de distinto G2 paran.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from musepipe.models.accretion import mdot_mc
from musepipe.stages import stage_g2_measure_lines as G2
from musepipe.stages import stage_h04r_response_injection as E4R
from musepipe.stages.stage_g3_accretion import compute_stage_g3_accretion, stage_g3_paths
from tests.test_g3_accretion_multiline import _cfg
from tests.test_h04r_rendimiento_fuente_r import _e4r_falso


class HalphaErrTotalTests(unittest.TestCase):
    def test_the_throughput_error_goes_in_quadrature(self):
        ha = SimpleNamespace(flux_fit=100.0, flux_fit_err=6.0, status="detected")
        out = G2.halpha_flux_err_total(ha, 0.045, "x")
        self.assertAlmostEqual(out["flux_fit_err_sys"], 4.5)
        self.assertAlmostEqual(out["flux_fit_err_total"], 7.5)
        self.assertEqual(out["status"], "detected")
        self.assertIsNone(out["reason"])

    def test_without_a_fit_there_is_nothing(self):
        for ha in (None, SimpleNamespace(flux_fit=float("nan"), flux_fit_err=float("nan"), status="upper_limit")):
            out = G2.halpha_flux_err_total(ha, 0.045, "x")
            self.assertIsNone(out["flux_fit_err_total"])
            self.assertTrue(out["reason"])


class ThroughputErrSourceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.paths = G2.stage_g2_paths("syn", project_root=self.root)
        self.cfg = {"run_id": "syn", "project_root": str(self.root)}

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_e4r_gives_it(self):
        self.assertEqual(G2._resolve_throughput_err(self.cfg, self.paths, "aperture"), (None, None))
        _e4r_falso(E4R.stage_h04r_paths("syn", self.root), T=0.99, err=0.045)
        con = {**self.cfg, "h04r_apply_to_methods": ["aperture"]}
        frac, fuente = G2._resolve_throughput_err(con, self.paths, "aperture")
        self.assertAlmostEqual(frac, 0.045 / 0.99)
        self.assertIn("T (+) q", fuente)
        self.assertEqual(G2._resolve_throughput_err(con, self.paths, "psffit"), (None, None))
        self.assertEqual(G2._resolve_throughput_err({**con, "g2_throughput": 0.9}, self.paths, "aperture"), (None, None))

    def test_with_the_knob_and_no_e4r_it_stops(self):
        with self.assertRaises(E4R.ResponseInjectionError):
            G2._resolve_throughput_err({**self.cfg, "h04r_apply_to_methods": ["aperture"]}, self.paths, "aperture")


class MdotMcTests(unittest.TestCase):
    ARGS = (3.0e-7, 0.0167, 0.0014, 0.135, 0.017, 0.41)

    def test_without_the_flux_term_it_is_the_same(self):
        self.assertEqual(mdot_mc(*self.ARGS, n_mc=500, seed=3),
                         mdot_mc(*self.ARGS, n_mc=500, seed=3, flux_frac_err=0.0, flux_log_slope=1.13))

    def test_the_flux_draw_comes_after_the_others(self):
        base = mdot_mc(*self.ARGS, n_mc=500, seed=3)
        cero = mdot_mc(*self.ARGS, n_mc=500, seed=3, flux_frac_err=0.2, flux_log_slope=0.0)   # F**0 = 1
        for k in ("p16", "p50", "p84"):
            self.assertEqual(cero[k], base[k])
        ancho = mdot_mc(*self.ARGS, n_mc=500, seed=3, flux_frac_err=0.5, flux_log_slope=1.13)
        self.assertGreater(math.log10(ancho["p84"] / ancho["p16"]), math.log10(base["p84"] / base["p16"]))
        self.assertEqual(ancho["flux_frac_err"], 0.5)


def _run_detected(tmp, flux=2130.0, err=130.0):
    rundir = Path(tmp) / "runs" / "syn"
    (rundir / "tables").mkdir(parents=True)
    (rundir / "stages").mkdir(parents=True)
    with (rundir / "tables" / "g2_line_measurements.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "rest_A", "status", "flux_upper_limit_5sigma", "flux_direct", "flux_fit", "flux_fit_err"])
        w.writerow(["Halpha", "6562.80", "detected", "", "2000.0", str(flux), str(err)])
    return Path(tmp)


def _g2_qc(paths, flux=2130.0, err=130.0, frac=0.045):
    blk = G2.halpha_flux_err_total(SimpleNamespace(flux_fit=flux, flux_fit_err=err, status="detected"), frac, "test")
    paths["stage_g2_qc_json"].write_text(json.dumps({"halpha_flux_err_total": blk}))


class G3Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _run_detected(self._tmp.name)
        self.paths = stage_g3_paths("syn", project_root=self.root)
        self.cfg = _cfg()

    def tearDown(self):
        self._tmp.cleanup()

    def _filas(self, rows):
        return {r["property"]: r for r in rows}

    def test_without_the_g2_block_nothing_changes(self):
        rows, qc = compute_stage_g3_accretion(self.cfg, self.paths)
        self.paths["stage_g2_qc_json"].write_text(json.dumps({"throughput_applied": 1.0}))   # G2 de siempre
        rows2, qc2 = compute_stage_g3_accretion(self.cfg, self.paths)
        self.assertEqual(rows, rows2)
        self.assertNotIn("halpha_flux_error_propagated", qc2)
        self.assertEqual(self._filas(rows)["l_acc_Halpha"]["err_sys"], "")

    def test_with_it_l_acc_and_mdot_carry_the_flux_error(self):
        sin = self._filas(compute_stage_g3_accretion(self.cfg, self.paths)[0])
        _g2_qc(self.paths)
        rows, qc = compute_stage_g3_accretion(self.cfg, self.paths)
        con = self._filas(rows)
        L = con["l_acc_Halpha"]["value"]
        self.assertEqual(L, sin["l_acc_Halpha"]["value"])                          # el valor no se mueve
        self.assertAlmostEqual(con["l_acc_Halpha"]["err_stat_lo"], 1.13 * (130.0 / 2130.0) * L)
        self.assertAlmostEqual(con["l_acc_Halpha"]["err_sys"], 1.13 * 0.045 * L)
        self.assertAlmostEqual(con["l_acc_combined"]["err_sys"], 1.13 * 0.045 * con["l_acc_combined"]["value"])
        ancho = math.log10(con["mdot"]["err_stat_hi"] / con["mdot"]["err_stat_lo"])
        base = math.log10(sin["mdot"]["err_stat_hi"] / sin["mdot"]["err_stat_lo"])
        self.assertGreater(ancho, base)
        p = qc["halpha_flux_error_propagated"]
        self.assertAlmostEqual(p["flux_frac_total"], math.hypot(130.0, 0.045 * 2130.0) / 2130.0)
        self.assertEqual(p["weight_in_combination"], 1.0)
        self.assertAlmostEqual(p["flux_log_slope"], 1.13)
        # V5 compara con H03 a igualdad de entradas: sin el término del flujo
        self.assertEqual(qc["halpha_h03_consistency_v5"],
                         compute_stage_g3_accretion(self.cfg, {**self.paths, "stage_g2_qc_json": Path("/no")})[1]
                         ["halpha_h03_consistency_v5"])

    def test_a_table_and_a_qc_from_different_g2_runs_stop(self):
        _g2_qc(self.paths, flux=2200.0)
        with self.assertRaisesRegex(RuntimeError, "no son del mismo G2"):
            compute_stage_g3_accretion(self.cfg, self.paths)

    def test_a_limit_takes_nothing(self):
        lim = tempfile.TemporaryDirectory()
        try:
            from tests.test_g3_accretion_multiline import _make_run
            root = _make_run(lim.name)
            paths = stage_g3_paths("syn", project_root=root)
            blk = G2.halpha_flux_err_total(SimpleNamespace(flux_fit=float("nan"), flux_fit_err=float("nan"),
                                                           status="upper_limit"), 0.02, "test")
            paths["stage_g2_qc_json"].write_text(json.dumps({"halpha_flux_err_total": blk}))
            rows, qc = compute_stage_g3_accretion(self.cfg, paths)
            self.assertIn("reason", qc["halpha_flux_error_propagated"])
            self.assertEqual(self._filas(rows)["l_acc_Halpha"]["err_sys"], "")
        finally:
            lim.cleanup()


if __name__ == "__main__":
    unittest.main()
