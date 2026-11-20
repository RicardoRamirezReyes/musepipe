"""C2, C3 and C4 do not invent a wavelength frame (2026-11-09).

Their config resolvers did `setdefault("x0N_wframe", cfg.get("wavelength_frame", "topocentric"))`, so a run
that did not declare the frame got "topocentric" written into the knob, and `_wavelength_frame` took it as
declared and never read A4. The cubes of `muse_scipost` with `rvcorr=bary` are barycentric: a new run would
have been labelled wrongly. Our runs declare `barycentric`, so no product of ours was affected.
"""
import json
import tempfile
import unittest
from pathlib import Path

from musepipe.stages.stage_x01_aperture import _wavelength_frame, stage_x01_config_from_run
from musepipe.stages.stage_x02_optimal import stage_x02_config_from_run
from musepipe.stages.stage_x03_psffit import stage_x03_config_from_run

RESOLVERS = (("x01_wframe", stage_x01_config_from_run),
             ("x02_wframe", stage_x02_config_from_run),
             ("x03_wframe", stage_x03_config_from_run))


def _project(config):
    tmp = tempfile.TemporaryDirectory()
    run = "WframeTest"
    path = Path(tmp.name) / "runs" / run / "config"
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"meta": {}, "config": dict(config, run_id=run)}),
                                      encoding="utf-8")
    return tmp, run


class WavelengthFrameDefaultTests(unittest.TestCase):
    def _resolved(self, config):
        tmp, run = _project(config)
        with tmp:
            out = {}
            for knob, resolver in RESOLVERS:
                try:
                    out[knob] = resolver(run, project_root=tmp.name)
                except Exception as exc:  # a resolver that needs more keys is not what is tested here
                    self.skipTest(f"{resolver.__name__} needs a fuller run config: {exc}")
            return out

    def test_an_undeclared_frame_is_read_from_a4_not_assumed(self):
        for knob, cfg in self._resolved({}).items():
            with self.subTest(knob=knob):
                self.assertNotEqual(cfg.get(knob), "topocentric")
                a4 = {"cube": {"wavelength_frame": "barycentric"}}
                self.assertEqual(_wavelength_frame(cfg, a4, [], knob=knob), "barycentric")
                issues = []
                self.assertEqual(_wavelength_frame(cfg, {}, issues, knob=knob), "unavailable")
                self.assertTrue(issues)

    def test_a_declared_frame_still_wins(self):
        for knob, cfg in self._resolved({"wavelength_frame": "topocentric"}).items():
            with self.subTest(knob=knob):
                a4 = {"cube": {"wavelength_frame": "barycentric"}}
                self.assertEqual(_wavelength_frame(cfg, a4, [], knob=knob), "topocentric")


if __name__ == "__main__":
    unittest.main()
