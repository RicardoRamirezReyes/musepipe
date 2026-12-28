"""C7 y E4b con los controles de C2 por defecto (cambio 15 de la re-corrida final, 2026-12-22).

C7 (`stage_x06_perexp`) y E4b (`stage_h04b_perexp_injection`) tomaban su número de posiciones de control de
`x01_n_controls`, una clave que C2 no tiene y que ningún run declara: siempre 8 posiciones, 7 controles, contra los 33
de C2 (`x01_control_apertures` = 38 en los runs; se excluyen las de menos de 25 grados del compañero). Ahora lo leen del
config RESUELTO de C2. Un `x06_n_controls` / `x06b_n_controls` declarado sigue mandando.

Medido aparte (`~/muse_sesion_20261221/cambio15/mide.py`, sin escribir): en los runs del paper y en los finales,
33 controles en C7 y E4b, en la misma rejilla de ángulos que C2 (paso 9.47 grados, de 28 a 331).
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

from musepipe.apertures import same_radius_control_positions
from musepipe.stages import stage_h04b_perexp_injection as H4B
from musepipe.stages import stage_x06_perexp as X6
from musepipe.stages.stage_x01_perexp import control_positions


def _run(root, **config):
    run = Path(root) / "runs" / "obj"
    (run / "config").mkdir(parents=True)
    (run / "stages").mkdir()
    cfg = {"run_id": "obj", "x01_apertures": [{"kind": "box", "size": 3}], **config}
    (run / "config" / "config.json").write_text(json.dumps({"meta": {}, "config": cfg}), encoding="utf-8")
    return run


class NumeroDeControlesTests(unittest.TestCase):
    """El número de posiciones que resuelven C7 (`x06_n_controls`) y E4b (`x06b_n_controls`)."""

    ETAPAS = (("C7", X6.stage_x06_config_from_run, "x06_n_controls"),
              ("E4b", H4B.stage_h04b_config_from_run, "x06b_n_controls"))

    def _resuelve(self, **config):
        with tempfile.TemporaryDirectory() as tmp:
            _run(tmp, **config)
            return {etapa: f("obj", project_root=tmp)[clave] for etapa, f, clave in self.ETAPAS}

    def test_el_de_C2(self):
        self.assertEqual(self._resuelve(x01_control_apertures=38), {"C7": 38, "E4b": 38})

    def test_la_clave_vieja_de_C2_tambien_llega(self):
        # C2 resuelve `x01_control_apertures` desde `stage07_control_apertures`: C7 y E4b lo heredan.
        self.assertEqual(self._resuelve(stage07_control_apertures=20), {"C7": 20, "E4b": 20})

    def test_sin_nada_8_como_C2(self):
        self.assertEqual(self._resuelve(), {"C7": 8, "E4b": 8})

    def test_la_clave_que_no_existe_ya_no_se_lee(self):
        self.assertEqual(self._resuelve(x01_n_controls=12, x01_control_apertures=38), {"C7": 38, "E4b": 38})

    def test_lo_declarado_manda(self):
        self.assertEqual(self._resuelve(x01_control_apertures=38, x06_n_controls=54, x06b_n_controls=6),
                         {"C7": 54, "E4b": 6})


class LosMismosControlesQueC2Tests(unittest.TestCase):
    """Con el número de C2, C7 y E4b ponen sus controles en los mismos ángulos que C2."""

    def test_38_posiciones_dan_los_33_controles_de_C2(self):
        star, comp = (100.0, 100.0), (100.0, 146.6)   # un compañero a 46.6 px, como 42B b
        c7 = same_radius_control_positions(comp, star, 200, 200, n_positions=38)
        c2 = control_positions(comp, star, 200, 200, {"kind": "box", "size": 3},
                               n_controls=38, exclude_angle_deg=25.0)
        self.assertEqual(len(c7), 33)
        self.assertEqual(sorted(c7), sorted(c2))
        angulos = sorted(math.degrees(math.atan2(y - star[0], x - star[1])) % 360 for y, x in c7)
        self.assertGreater(min(angulos), 25.0)
        self.assertLess(max(angulos), 335.0)

    def test_con_8_eran_7(self):
        star, comp = (100.0, 100.0), (100.0, 146.6)
        self.assertEqual(len(same_radius_control_positions(comp, star, 200, 200, n_positions=8)), 7)


if __name__ == "__main__":
    unittest.main()
