"""E3 lee el throughput al flujo del umbral o del límite (cambio 8 de la re-corrida final; 2.ª auditoría, H5).

El eje `input_snr` de E4 no está en σ del ruido (`sigma_flux` es el 1 % del flujo de la inyección de calibración):
leer en él el S/N del umbral es leer a flujos 3–4 veces mayores. Con `h03_throughput_axis = "injected_flux"`, E3 lee
el throughput en el flujo inyectado (`injected_flux` de E4, `line_flux` de E4r) al `f_stat_99` del umbral o del límite,
en unidades nativas. Sin la clave, lo de siempre (al bit).

Sintéticos: el knob; la interpolación en los dos ejes; E4r por `line_flux`; los errores; E3 entero con y sin el knob.
Reales (`external_data`, `slow`): en los dos runs del paper, sin escribir, sin el knob la tabla de disco al bit y con
él el throughput de cada método es la mediana de E4 por flujo inyectado interpolada en `f_stat_99`.
"""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from musepipe.stages import stage_h03_limits as E3
from tests._datos import raiz_proyecto
from tests.test_h03_chain import h03_physical_config
from tests.test_h04r_rendimiento_fuente_r import _e3_aperture

AXIS = {E3.THROUGHPUT_AXIS_KEY: "injected_flux"}


def _fila(method="a", snr=1.0, flux=100.0, T=0.9, err=0.01, factor=1.0, variant="nominal"):
    return {"method": method, "variant": variant, "template_factor": factor, "snr": snr, "injected_flux": flux,
            "throughput": T, "throughput_err": err}


#: T crece con el flujo; en S/N el eje está estirado ×4 respecto del flujo (como en E4: snr = flujo / (100 × 4)).
FILAS = [_fila(snr=s, flux=f, T=t) for s, f, t in ((0.25, 100.0, 0.80), (0.5, 200.0, 0.90), (1.0, 400.0, 0.96),
                                                     (4.0, 1600.0, 1.00))]


class AxisKnobTests(unittest.TestCase):
    def test_without_the_key_it_is_snr(self):
        self.assertEqual(E3.throughput_axis({}), ("snr", "default"))
        self.assertEqual(E3.throughput_axis(None), ("snr", "default"))
        self.assertEqual(E3.throughput_axis(AXIS), ("injected_flux", f"config.{E3.THROUGHPUT_AXIS_KEY}"))

    def test_an_unknown_axis_stops(self):
        with self.assertRaises(RuntimeError):
            E3.throughput_axis({E3.THROUGHPUT_AXIS_KEY: "flux"})


class InterpolationTests(unittest.TestCase):
    def test_default_is_the_snr_axis_as_always(self):
        out = E3.interpolate_throughput(FILAS, "a", 1.0, 0.75)
        self.assertAlmostEqual(out["throughput"], 0.93)               # entre 0.5 (0.90) y 1.0 (0.96)
        self.assertEqual(out["snr_for_throughput"], 0.75)
        self.assertEqual(set(out), {"throughput", "throughput_err", "snr_for_throughput", "throughput_source", "psf_term"})
        self.assertTrue(out["throughput_source"].startswith("linear_interpolation; psf term"))

    def test_the_flux_axis_reads_at_the_flux(self):
        out = E3.interpolate_throughput(FILAS, "a", 1.0, 3.0, axis="injected_flux", flux_target=300.0)
        self.assertAlmostEqual(out["throughput"], 0.93)               # entre 200 (0.90) y 400 (0.96)
        self.assertEqual(out["snr_for_throughput"], 3.0)              # sigue siendo el S/N del umbral o del límite
        self.assertEqual(out["flux_for_throughput"], 300.0)
        self.assertIn("at injected flux 300", out["throughput_source"])
        # el mismo S/N en el eje de siempre cae en otra parte de la curva
        self.assertAlmostEqual(E3.interpolate_throughput(FILAS, "a", 1.0, 3.0)["throughput"],
                               0.96 + (1.00 - 0.96) * (3.0 - 1.0) / 3.0)

    def test_edges_are_declared(self):
        out = E3.interpolate_throughput(FILAS, "a", 1.0, 0.1, axis="injected_flux", flux_target=50.0)
        self.assertEqual(out["throughput"], 0.80)
        self.assertTrue(out["throughput_source"].startswith("lower_edge at injected flux 50"))

    def test_e4r_rows_are_read_by_line_flux(self):
        filas = [{"method": "aperture", "variant": "nominal", "template_factor": 1.0, "snr": s, "line_flux": f,
                  "throughput": t, "throughput_err": 0.02} for s, f, t in ((3.0, 300.0, 0.99), (5.0, 500.0, 1.01))]
        out = E3.interpolate_throughput(filas, "aperture", 1.0, 4.5, response_source=True,
                                        axis="injected_flux", flux_target=400.0)
        self.assertAlmostEqual(out["throughput"], 1.00)
        self.assertEqual(out["psf_term"], "not_applicable_response_source")

    def test_bad_inputs_stop(self):
        with self.assertRaises(RuntimeError):
            E3.interpolate_throughput(FILAS, "a", 1.0, 3.0, axis="injected_flux")            # sin flujo
        sin_flujo = [{k: v for k, v in f.items() if k != "injected_flux"} for f in FILAS]
        with self.assertRaisesRegex(RuntimeError, "injected-flux column"):
            E3.interpolate_throughput(sin_flujo, "a", 1.0, 3.0, axis="injected_flux", flux_target=300.0)
        with self.assertRaises(RuntimeError):
            E3._throughput_records(FILAS, axis="flux")


class E3WiringTests(unittest.TestCase):
    """E3 entero (sintético, `aperture`): sin el knob lee en S/N; con él, al flujo de su `f_stat_99`."""

    FLUJOS = (1.0e-17, 3.0e-17, 9.0e-17, 2.7e-16)
    TS = (0.50, 0.70, 0.90, 0.95)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.paths = E3.stage_h03_paths("syn", project_root=root)
        _e3_aperture(self.paths)
        with self.paths["injection_throughput_csv"].open("w", newline="", encoding="utf-8") as h:
            wr = csv.DictWriter(h, fieldnames=["method", "template_factor", "snr", "injected_flux", "throughput",
                                               "throughput_err"])
            wr.writeheader()
            for f in (1.0, 2.0):
                for k, (flujo, T) in enumerate(zip(self.FLUJOS, self.TS)):
                    wr.writerow({"method": "aperture", "template_factor": f, "snr": 3.0 * (k + 1),
                                 "injected_flux": flujo, "throughput": T, "throughput_err": 0.01})
        cfg = h03_physical_config("syn", root)
        cfg.update({"h03_canonical_method": "aperture",
                    "h03_matched_sigma_by_method": {"aperture": {"1": 2.0e-17, "2": 3.0e-17}}})
        self.cfg = cfg

    def tearDown(self):
        self._tmp.cleanup()

    def _filas(self, product):
        return {r["template_factor"]: r for r in product.rows if r["row_kind"] == "method"}

    def test_without_the_knob_nothing_changes(self):
        p = E3.compute_stage_h03_products(self.cfg, self.paths)
        self.assertEqual(p.qc["throughput_axis"]["axis"], "snr")
        self.assertEqual(p.qc["throughput_axis"]["source"], "default")
        f1 = self._filas(p)[1.0]
        self.assertNotIn("injected flux", f1["throughput_source"])
        esperado = np.interp(f1["snr_for_throughput"], [3.0, 6.0, 9.0, 12.0], self.TS)
        self.assertAlmostEqual(f1["throughput"], float(esperado))

    def test_with_the_knob_it_reads_at_f_stat(self):
        sin = self._filas(E3.compute_stage_h03_products(self.cfg, self.paths))
        p = E3.compute_stage_h03_products({**self.cfg, **AXIS}, self.paths)
        self.assertEqual(p.qc["throughput_axis"]["axis"], "injected_flux")
        for factor, f in self._filas(p).items():
            with self.subTest(factor=factor):
                esperado = float(np.interp(f["f_stat_99"], self.FLUJOS, self.TS))      # unidad nativa = cgs aquí
                self.assertAlmostEqual(f["throughput"], esperado, places=12)
                self.assertAlmostEqual(f["f_lim_observed"], f["f_stat_99"] / esperado, delta=1e-12 * f["f_stat_99"])
                self.assertEqual(f["snr_for_throughput"], sin[factor]["snr_for_throughput"])
                self.assertEqual(f["f_stat_99"], sin[factor]["f_stat_99"])            # solo cambia el throughput
                self.assertIn("at injected flux", f["throughput_source"])


RUNS_DEL_PAPER = ("ROXs42Bb_sinbanda_20261111", "ROXs12b_sin270_20261115")


def _hay_runs():
    for run in RUNS_DEL_PAPER:
        t = raiz_proyecto() / "runs" / run / "tables"
        for f in ("halpha_upper_limits.csv", "injection_throughput_by_method.csv"):
            if not (t / f).exists():
                return False, f"falta {t / f}"
    return True, ""


_OK, _MOTIVO = _hay_runs()


@pytest.mark.external_data
@pytest.mark.slow
@unittest.skipUnless(_OK, _MOTIVO)
class PaperRunTests(unittest.TestCase):
    """En los dos runs del paper, sin escribir: sin el knob la tabla de disco al bit; con él, la mediana de E4 por
    flujo inyectado interpolada en `f_stat_99` (en unidades nativas)."""

    def test_default_is_the_disk_and_the_flux_axis_is_e4_by_flux(self):
        root = raiz_proyecto()
        for run in RUNS_DEL_PAPER:
            with self.subTest(run=run):
                cfg = E3.stage_h03_config_from_run(run, project_root=root)
                paths = E3.stage_h03_paths(run, project_root=root)
                antes = {p: p.stat().st_mtime_ns for d in (paths["paths"].stage_dir, paths["paths"].table_dir)
                         for p in d.iterdir()}
                sin = E3.compute_stage_h03_products(cfg, paths)
                con = E3.compute_stage_h03_products({**cfg, **AXIS}, paths)
                disco = {(r["method"], r["template_factor"], r["row_kind"]): r
                         for r in csv.DictReader((paths["paths"].table_dir / "halpha_upper_limits.csv").open())}
                for r in sin.rows:
                    d = disco[(r["method"], str(r["template_factor"]), r["row_kind"])]
                    for k in ("throughput", "throughput_err", "f_stat_99", "f_lim_observed", "snr_for_throughput"):
                        self.assertEqual(repr(float(r[k])), repr(float(d[k])), (r["method"], k))
                unidad = float(E3.resolve_flux_unit_cgs(cfg, paths, con.qc["canonical_method"]))
                e4 = list(csv.DictReader((paths["paths"].table_dir / "injection_throughput_by_method.csv").open()))
                for r in con.rows:
                    if r["row_kind"] != "method":
                        continue
                    grupos = {}
                    for x in e4:
                        if (x["method"] == r["method"] and (x.get("variant") or "nominal") == "nominal"
                                and math.isclose(float(x["template_factor"]), float(r["template_factor"]))
                                and x["throughput"] not in ("", "nan")):
                            grupos.setdefault(float(x["injected_flux"]), []).append(float(x["throughput"]))
                    xs = sorted(grupos)
                    ys = [float(np.median(grupos[k])) for k in xs]
                    esperado = float(np.interp(r["f_stat_99"] / unidad, xs, ys))
                    self.assertAlmostEqual(r["throughput"], esperado, places=12, msg=(r["method"], r["template_factor"]))
                ahora = {p: p.stat().st_mtime_ns for d in (paths["paths"].stage_dir, paths["paths"].table_dir)
                         for p in d.iterdir()}
                self.assertEqual(ahora, antes)


if __name__ == "__main__":
    unittest.main()
