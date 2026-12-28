"""E4 deja fuera a Aperture cuando C2 extrae por exposición (cambio 16 de la re-corrida final, 2026-12-22).

E4 inyecta en el cubo combinado y mide cada esquema copiando su llamada de producción; la de Aperture es
`x01_extraction_inputs` («igual que C2»), que el cambio 1 niega con `x01_extraction = per_exposure` porque mediría el
rendimiento de otro espectro. Así E4 fallaba al arrancar en los runs finales (lote del 22-12). Ahora, en ese modo:

- `h04_methods` queda sin Aperture y `h04_methods_skipped` dice por qué (pedirlo a mano es un error);
- el extractor de Aperture no se arma, el continuo inyectado sale de los esquemas del cubo y la jerarquía V4 (que
  compara con Aperture) es `not_applicable`; el QC lo declara en `methods_skipped`;
- el rendimiento de Aperture es el de E4r (cambio 5), que ya leen E3 y G2.
Sin `per_exposure`, E4 es la de siempre.

Medido aparte, en memoria (`~/muse_sesion_20261222/cambio16/`): en el run final de 42B b una E4 reducida corre de punta
a punta con los cinco esquemas del cubo; en el espejo del 20-12, E3 da las mismas filas con y sin las filas de
Aperture en la tabla de E4.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.stages import stage_h04_injection as H4
from tests.test_compare_verdicts import make_product, make_wave

CINCO = ["optimal_ls", "optimal_psfsub", "psffit", "sgf", "lpm"]


def _run(root, **config):
    run = Path(root) / "runs" / "RUN_X"
    (run / "config").mkdir(parents=True)
    (run / "stages").mkdir()
    (run / "config" / "config.json").write_text(
        json.dumps({"meta": {}, "config": {"run_id": "RUN_X", **config}}), encoding="utf-8")
    return run


class MetodosDeE4Tests(unittest.TestCase):
    def test_sin_por_exposicion_los_seis_de_siempre(self):
        cfg = H4.skip_per_exposure_aperture({"h04_methods": list(H4.DEFAULT_METHODS)}, declared=False)
        self.assertEqual(cfg["h04_methods"], list(H4.DEFAULT_METHODS))
        self.assertNotIn("h04_methods_skipped", cfg)

    def test_por_exposicion_quita_aperture_y_dice_por_que(self):
        cfg = H4.skip_per_exposure_aperture(
            {"x01_extraction": "per_exposure", "h04_methods": list(H4.DEFAULT_METHODS)}, declared=False)
        self.assertEqual(cfg["h04_methods"], CINCO)
        self.assertIn("E4r", cfg["h04_methods_skipped"]["aperture"])

    def test_pedir_aperture_a_mano_en_ese_modo_es_un_error(self):
        with self.assertRaisesRegex(ValueError, "h04_methods"):
            H4.skip_per_exposure_aperture(
                {"x01_extraction": "per_exposure", "h04_methods": ["aperture", "psffit"]}, declared=True)

    def test_declarado_sin_aperture_vale(self):
        cfg = H4.skip_per_exposure_aperture(
            {"x01_extraction": "per_exposure", "h04_methods": ["psffit", "sgf"]}, declared=True)
        self.assertEqual(cfg["h04_methods"], ["psffit", "sgf"])
        self.assertIn("aperture", cfg["h04_methods_skipped"])

    def test_la_config_resuelta_de_un_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run(tmp, x01_extraction="per_exposure")
            cfg = H4.stage_h04_config_from_run("RUN_X", project_root=tmp)
            self.assertEqual(cfg["h04_methods"], CINCO)
        with tempfile.TemporaryDirectory() as tmp:
            _run(tmp)
            cfg = H4.stage_h04_config_from_run("RUN_X", project_root=tmp)
            self.assertEqual(cfg["h04_methods"], list(H4.DEFAULT_METHODS))
            self.assertNotIn("h04_methods_skipped", cfg)


class JerarquiaV4Tests(unittest.TestCase):
    @staticmethod
    def _filas(med):
        return [{"method": m, "variant": "nominal", "continuum_mode": "none", "template_factor": 1.0,
                 "input_snr": 5.0, "throughput": t} for m, t in med.items()]

    def test_sin_aperture_no_aplica(self):
        v4 = H4._v4_hierarchy(self._filas({"psffit": 0.99, "optimal_ls": 0.96}), skipped=("aperture",))
        self.assertEqual(v4["status"], "not_applicable")
        self.assertIn("aperture", v4["reason"])

    def test_con_aperture_lo_de_siempre(self):
        filas = self._filas({"aperture": 1.0, "psffit": 0.90, "optimal_ls": 0.99})
        self.assertEqual(H4._v4_hierarchy(filas), H4._v4_hierarchy(filas, skipped=()))
        self.assertEqual(H4._v4_hierarchy(filas)["status"], "fail")   # psffit + 0.05 < aperture


class ContinuoInyectadoTests(unittest.TestCase):
    """Sin un nivel declarado, E4 inyecta la mediana del continuo de los esquemas que lo conservan."""

    def _niveles(self, skipped):
        wave = make_wave()
        niveles = {"aperture": 100.0, "optimal_ls": 10.0, "optimal_psfsub": 20.0, "psffit": 30.0}
        nombres = {"aperture": "spec_aperture_object.fits", "optimal_ls": "spec_optimal_object.fits",
                   "optimal_psfsub": "spec_optimal_psfsub_object.fits", "psffit": "spec_psffit_object.fits"}
        with tempfile.TemporaryDirectory() as tmp:
            _run(tmp)
            paths = H4.stage_h04_paths("RUN_X", tmp)
            for m, v in niveles.items():
                make_product(m, np.full(wave.size, v)).write(paths["paths"].stage_dir / nombres[m])
            cfg = {"h04_methods_skipped": {"aperture": "x"}} if skipped else {}
            return H4.resolve_continuum_injection(cfg, paths)

    def test_con_aperture_la_mediana_de_los_cuatro(self):
        info = self._niveles(skipped=False)
        self.assertEqual(sorted(info["by_method"]), ["aperture", "optimal_ls", "optimal_psfsub", "psffit"])
        self.assertAlmostEqual(info["value"], 25.0)

    def test_sin_aperture_la_de_los_tres_del_cubo(self):
        info = self._niveles(skipped=True)
        self.assertEqual(sorted(info["by_method"]), ["optimal_ls", "optimal_psfsub", "psffit"])
        self.assertAlmostEqual(info["value"], 20.0)


if __name__ == "__main__":
    unittest.main()
