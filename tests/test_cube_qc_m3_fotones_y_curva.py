"""A4/M3 after 2026-11-09: the Gaia passband weighted as a photon counter, and a growth curve that says
whether it converged.

Two faults of the M3 of the paper runs (found preparing the note for Christian Flores):
- the photon response of `gaia_dr3_RP.csv` was averaged as an energy response, so the synthetic flux did
  not match the catalogue reference `f_nu * c / pivot**2`, whose pivot (7769.02 A) is the PHOTON pivot;
- the growth curve stopped at the largest radius that fitted (80 px) while still growing 4.6 % per step,
  and wrote it as a plateau.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musepipe.qc.cube_qc import (
    _module_passband_dir,
    _rp_truncation_correction,
    compute_m3_flux,
    load_passband_csv,
    synthetic_band_flux,
)

C_A_PER_S = 2.99792458e18


def _pivot(w, s, photon):
    if photon:
        return float(np.sqrt(np.trapz(s * w, w) / np.trapz(s / w, w)))
    return float(np.sqrt(np.trapz(s, w) / np.trapz(s / w**2, w)))


class PhotonWeightingTests(unittest.TestCase):
    def setUp(self):
        self.w, self.s = load_passband_csv(_module_passband_dir() / "gaia_dr3_RP.csv")

    def test_the_rp_file_pivot_is_the_photon_pivot_of_the_config(self):
        # 7769.0226260418 is the pivot that the run configs (and SVO) give for RP.
        self.assertAlmostEqual(_pivot(self.w, self.s, photon=True), 7769.02, delta=0.05)
        self.assertGreater(abs(_pivot(self.w, self.s, photon=False) - 7769.02), 100.0)

    def test_a_flat_fnu_spectrum_gives_the_catalogue_flux_only_with_photon_weighting(self):
        # The catalogue reference is f_nu * c / pivot**2: a source with flat f_nu must reproduce it.
        f_nu = 3.7e-26
        wave = np.arange(float(self.w[0]), float(self.w[-1]) + 0.5, 0.5)
        flam = f_nu * C_A_PER_S / wave**2
        ref = f_nu * C_A_PER_S / 7769.0226260418**2
        photon = synthetic_band_flux(wave, flam, self.w, self.s)
        energy = synthetic_band_flux(wave, flam, self.w, self.s, photon=False)
        self.assertAlmostEqual(photon / ref, 1.0, delta=2e-4)
        self.assertGreater(abs(energy / ref - 1.0), 0.02)

    def test_a_flat_flambda_spectrum_is_the_same_with_both_weightings(self):
        wave = np.arange(6000.0, 11000.0, 1.0)
        flat = np.full_like(wave, 123.0)
        self.assertAlmostEqual(synthetic_band_flux(wave, flat, self.w, self.s), 123.0, places=9)
        self.assertAlmostEqual(synthetic_band_flux(wave, flat, self.w, self.s, photon=False), 123.0, places=9)

    def test_photon_weighting_raises_the_mean_of_a_red_spectrum(self):
        wave = np.arange(6000.0, 11000.0, 1.0)
        red = (wave / 7000.0) ** 2
        self.assertGreater(synthetic_band_flux(wave, red, self.w, self.s),
                           synthetic_band_flux(wave, red, self.w, self.s, photon=False))

    def test_the_tail_correction_closes_the_band_with_the_same_weighting(self):
        # A pure power law cut at the MUSE edge: in-band mean x correction = full-band mean.
        full = np.arange(float(self.w[0]), float(self.w[-1]) + 1.0, 1.0)
        muse = full[full <= 9349.5]
        law = lambda x: (x / 8000.0) ** 1.7  # noqa: E731
        for photon in (True, False):
            corr, _slope = _rp_truncation_correction(muse, law(muse), self.w, self.s, photon=photon)
            inband = synthetic_band_flux(muse, law(muse), self.w, self.s, photon=photon)
            whole = synthetic_band_flux(full, law(full), self.w, self.s, photon=photon)
            self.assertAlmostEqual(inband * corr / whole, 1.0, delta=2e-3, msg=f"photon={photon}")


def _write_flat_passband(tmp):
    path = Path(tmp) / "test_RP.csv"
    grid = np.arange(6100.0, 9010.0, 10.0)
    path.write_text("wavelength_A,response_photon\n" + "".join(f"{w:.4f},1.0\n" for w in grid), encoding="utf-8")
    return path


def _cfg(tmp, ref_cgs, **extra):
    cfg = {"m3_recommended_band": "RP", "m3_flux_unit_cgs": 1e-20, "m3_passband_dir": str(tmp),
           "m3_passbands": {"RP": {"file": "test_RP.csv", "mag": 12.0, "ref_flambda_cgs": ref_cgs,
                                   "muse_overlap_frac": 1.0}}}
    cfg.update(extra)
    return cfg


class GrowthCurveTests(unittest.TestCase):
    """A source whose halo keeps growing past the edge of a small cube."""

    def _cube(self, n, halo_sigma_px=40.0):
        wave = np.arange(5000.0, 9300.0, 20.0)
        c = n // 2
        yy, xx = np.indices((n, n), dtype=np.float64)
        r = np.hypot(yy - c, xx - c)
        img = np.exp(-0.5 * (r / 2.0) ** 2) + 0.004 * np.exp(-0.5 * (r / halo_sigma_px) ** 2)
        img = img / img.sum() * 1000.0  # the TOTAL inside this cube
        return np.repeat(img[None], wave.size, axis=0), wave, (c, c)

    def test_a_curve_still_growing_at_the_edge_is_not_a_plateau(self):
        cube, wave, prim = self._cube(61)
        with tempfile.TemporaryDirectory() as tmp:
            _write_flat_passband(tmp)
            m3 = compute_m3_flux(cube, wave, _cfg(tmp, 1000.0e-20), primary_yx=prim,
                                 aperture_correction="growth_curve", growth_radii_px=[5, 10, 20, 30])
        self.assertEqual(m3["plateau_radius_px"], 30.0)  # the largest radius that fits
        self.assertFalse(m3["growth_converged"])
        self.assertGreater(m3["growth_last_step_frac"], 0.01)
        # Whatever the factor, an unconverged curve is a lower bound: never green.
        self.assertNotEqual(m3["status"], "green")
        self.assertTrue(any(c and "NOT converged" in c for c in m3["caveats"]))

    def test_the_curve_goes_on_past_the_first_small_step(self):
        # The old loop stopped at the first step below tol; now it takes every radius that fits.
        cube, wave, prim = self._cube(161, halo_sigma_px=12.0)
        with tempfile.TemporaryDirectory() as tmp:
            _write_flat_passband(tmp)
            m3 = compute_m3_flux(cube, wave, _cfg(tmp, 1000.0e-20), primary_yx=prim,
                                 aperture_correction="growth_curve", growth_radii_px=[5, 10, 20, 40, 60, 79])
        radii = [p["radius_px"] for p in m3["growth_curve"]]
        self.assertEqual(radii, [5.0, 10.0, 20.0, 40.0, 60.0, 79.0])
        self.assertEqual(m3["plateau_radius_px"], 79.0)
        self.assertTrue(m3["growth_converged"])
        self.assertEqual(m3["growth_max_radius_in_cube_px"], 80.0)
        self.assertAlmostEqual(m3["flux_factor"], 1.0, delta=0.01)
        self.assertEqual(m3["status"], "green")
        self.assertEqual(m3["band_weighting"], "photon")

    def test_energy_weighting_is_still_available_and_recorded(self):
        cube, wave, prim = self._cube(61)
        with tempfile.TemporaryDirectory() as tmp:
            _write_flat_passband(tmp)
            m3 = compute_m3_flux(cube, wave, _cfg(tmp, 1000.0e-20, m3_band_weighting="energy"),
                                 primary_yx=prim, aperture_radius_px=10.0)
            self.assertEqual(m3["band_weighting"], "energy")
            self.assertIsNone(m3["growth_converged"])  # no growth curve asked
            with self.assertRaises(ValueError):
                compute_m3_flux(cube, wave, _cfg(tmp, 1.0, m3_band_weighting="photons"),
                                primary_yx=prim, aperture_radius_px=10.0)


if __name__ == "__main__":
    unittest.main()
