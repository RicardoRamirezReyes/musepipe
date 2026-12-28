#!/usr/bin/env python
"""WP-6 / G1 runner — extraction validation QC for an arbitrary run.

Reproduces the structure of ``runs/ROXs12b_B_adp/stages/stage_g1_qc.json`` (the
contract) using ONLY the public helpers in ``musepipe.covariance`` plus the
run's E4 injection-throughput table. No new covariance logic is invented here:
covariance comes from ``spectral_covariance_blocks`` / ``bootstrap_corr_length_error``
/ ``spatial_inflation_by_box`` and the per-method verdict from ``method_verdict``.

Assembly rules made explicit (they were embedded in the ad-hoc ADP G1 pass):
 - A method's throughput loss is ``throughput_real - 1`` (corrected in E3 by
   dividing by throughput); the PSF-model perturbation term is a no-op (0) because
   the injection PSF is flux-normalised — same placeholder as the ADP budget.
 - ``bias_bounded`` is False when the real-position throughput is below
   ``BIAS_BOUNDED_MIN_THROUGHPUT`` (0.4): such methods are insensitive at the
   companion edge and cannot be reliably throughput-corrected → ``rejected``
   (the documented ADP rationale for aperture / optimal_ls).

Usage: python scripts/run_g1.py --run-id ROXs12b_realigned
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from musepipe.config import load_run_config  # noqa: E402
from musepipe.covariance import (
    bootstrap_corr_length_error,
    combine_budget_quadrature,
    method_verdict,
    spatial_inflation_by_box,
    spatial_inflation_from_channel_differences,
    spectral_covariance_blocks,
)

BIAS_BOUNDED_MIN_THROUGHPUT = 0.4
BIAS_THRESHOLD = 0.05
# sgf/lpm added in WP-H2 (docs/2026-07-15_plan_integracion_halosub.md). Methods
# with no rows in the E4 table (historical runs) get verdict "absent": never
# validated, never mistaken for "rejected".
METHODS = ("aperture", "optimal_ls", "optimal_psfsub", "psffit", "sgf", "lpm")

#: Los controles de los que sale la covarianza espectral (cambio 14 de la re-corrida final, 2026-12-21): los del
#: metodo canonico, que es el espectro que ajusta G3 (``musepipe/models/observed.py`` lee esta covarianza del npz que
#: escribe G1). Antes eran siempre los de psffit. G1 corre antes que D1 y D2, asi que el canonico sale del config del
#: run (``x11_canonical_method``, o ``canonical_method``, el mismo orden que D2), no del QC de D2; sin ninguna de las
#: dos claves, ``psffit``: lo de siempre, al bit. Mismos nombres de fichero que D1 (``stage_x10_paths``).
CONTROLS_FILES = {
    "aperture": "spec_aperture_controls.npz",
    "optimal_ls": "spec_optimal_controls.npz",
    "optimal_psfsub": "spec_optimal_psfsub_controls.npz",
    "psffit": "spec_psffit_controls.npz",
    "sgf": "spec_sgf_controls.npz",
    "lpm": "spec_lpm_controls.npz",
}
DEFAULT_CONTROLS_METHOD = "psffit"
CANONICAL_KEYS = ("x11_canonical_method", "canonical_method")


def _thr(rows, method, pos, *, snr=5.0, fwhm_scale=1.0, variant="nominal"):
    vals = [
        float(r["throughput"])
        for r in rows
        if r["method"] == method
        and r["position_label"] == pos
        and r.get("variant", "nominal") == variant
        and float(r["snr"]) == snr
        and float(r.get("psf_fwhm_scale", 1.0)) == fwhm_scale
        and r["throughput"] not in ("", "nan")
    ]
    return float(np.median(vals)) if vals else float("nan")


def _stat_err_frac(rows, method):
    snrs = [
        float(r["recovered_snr"])
        for r in rows
        if r["method"] == method and r["position_label"] == "real"
        and float(r["snr"]) == 5.0 and r.get("recovered_snr") not in ("", "nan")
    ]
    snr = float(np.median(snrs)) if snrs else np.nan
    return float(1.0 / snr) if np.isfinite(snr) and snr > 0 else 0.2


def covariance_npz_payload(cov):
    """Arrays written to ``g1_channel_covariance.npz``.

    Emits BOTH the legacy per-block arrays (``block_z0``/``block_z1``/
    ``n_eff_over_n``/...) AND the schema the G3 consumer expects: ``block_bounds``
    (Nx2 [z0, z1] per block) and ``n_eff_over_n_by_block`` (read by
    ``musepipe.models.observed.rebin_for_fit``), plus ``rho_by_block`` /
    ``corr_length_by_block`` (validated by ``scripts/check_g3_real_inputs.py``).
    Without ``block_bounds`` the legacy-only file makes G3 fail with
    ``KeyError: 'block_bounds'``.
    """
    blocks = cov["blocks"]
    z0 = np.array([b["z0"] for b in blocks])
    z1 = np.array([b["z1"] for b in blocks])
    corr_len = np.array([b["corr_length_channels"] for b in blocks])
    neff = np.array([b["n_eff_over_n"] for b in blocks])
    rho = np.array([b["rho"] for b in blocks])
    return {
        # legacy schema (kept for backward compatibility)
        "block_z0": z0,
        "block_z1": z1,
        "corr_length_channels": corr_len,
        "n_eff_over_n": neff,
        "rho_stack": rho,
        # schema consumed by G3 (observed.rebin_for_fit) + check_g3_real_inputs
        "block_bounds": np.column_stack([z0, z1]),
        "n_eff_over_n_by_block": neff,
        "rho_by_block": rho,
        "corr_length_by_block": corr_len,
    }


def controls_method(cfg) -> tuple[str, str]:
    """(metodo cuyos controles dan la covarianza, de donde sale): el canonico del config, o psffit sin el."""
    for key in CANONICAL_KEYS:
        value = (cfg or {}).get(key)
        if value:
            if value not in CONTROLS_FILES:
                raise ValueError(f"G1: `{key}` = {value!r} no es un metodo con controles ({sorted(CONTROLS_FILES)}).")
            return str(value), f"config.{key}"
    return DEFAULT_CONTROLS_METHOD, "default_psffit"


def channel_covariance(stage_dir, method):
    """La covarianza espectral de G1 con los controles de ``method``. No escribe nada.

    Devuelve (cov, n_eff_med, boot_err, n_controles). Es lo que hacia ``build_g1`` en linea, en el mismo orden.
    """
    stage_dir = Path(stage_dir)
    z = np.load(stage_dir / CONTROLS_FILES[method], allow_pickle=True)
    ctrl = np.asarray(z["control_spectra"], dtype=np.float64)
    # G3 (observed.rebin_for_fit / _block_upper_waves, WP-G3R-6) requires the
    # covariance block_bounds to index the GOOD-channel subspace: the last bound
    # must equal n_good, not the full 3681. Restrict the controls to the stage04b
    # good channels before blocking so block_bounds cover exactly n_good.
    bad_mask_file = stage_dir / "stage04b_bad_wavelength_mask.npy"
    if bad_mask_file.exists():
        good = ~np.load(bad_mask_file).astype(bool)
        ctrl = ctrl[:, good]
    cov = spectral_covariance_blocks(ctrl, block_size=200, max_lag=15)
    neff_blocks = [b["n_eff_over_n"] for b in cov["blocks"] if np.isfinite(b["n_eff_over_n"])]
    n_eff_med = float(np.median(neff_blocks)) if neff_blocks else float("nan")
    boot_err = bootstrap_corr_length_error(ctrl, block_size=200, max_lag=15, n_boot=200, seed=0)
    return cov, n_eff_med, boot_err, int(ctrl.shape[0])


def build_g1(run_id, project_root=None):
    root = Path(project_root or Path.cwd()).resolve()
    run_dir = root / "runs" / run_id
    stage_dir = run_dir / "stages"
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(exist_ok=True)

    # --- spectral covariance from the canonical method's controls (cambio 14; psffit without the key) ---
    cfg = load_run_config(run_id, project_root=root).config
    cov_method, cov_method_source = controls_method(cfg)
    cov, n_eff_med, boot_err, n_ctrl = channel_covariance(stage_dir, cov_method)

    # --- spatial inflation: adjacent-channel differences in a source-free corner ---
    # Sobre diferencias de canales vecinos y no sobre una mediana de continuo: esta mide la estructura del halo
    # (5.5x / 19x), aquella el ruido remuestreado (1.7x / 1.8x). Auditoria del 2026-11-18, T11.
    band = (6600.0, 6800.0)
    with fits.open(stage_dir / "stage02_xcorr_cube_stack.fits", memmap=True) as h:
        wave = np.asarray(h["WAVELENGTH"].data, dtype=np.float64)
        idx = np.where(np.isfinite(wave) & (wave >= band[0]) & (wave <= band[1]))[0]
        data = h["CUBES"].data
        band_cube = np.asarray((data[0] if data.ndim == 4 else data)[idx[0]:idx[-1] + 1], dtype=np.float64)
    region = (slice(0, 60), slice(0, 60))  # away from primary (~85,85) and companion (~155,76)
    espacial = spatial_inflation_from_channel_differences(band_cube, region=region, boxes=(1, 2, 3, 4, 5),
                                                          n_samples=400, seed=0)
    spatial = espacial["by_box"]

    np.savez(stage_dir / "g1_channel_covariance.npz", **covariance_npz_payload(cov))

    # --- per-method bias budget + verdict from the E4 throughput table ---
    rows = list(csv.DictReader(open(tables_dir / "injection_throughput_by_method.csv")))
    budget_rows = []
    sens_rows = []
    verdicts = {}
    methods_present = {str(r["method"]) for r in rows}
    for m in METHODS:
        if m not in methods_present:
            verdicts[m] = "absent"
            continue
        t_real = _thr(rows, m, "real")
        bounded = bool(np.isfinite(t_real) and t_real >= BIAS_BOUNDED_MIN_THROUGHPUT)
        # throughput_loss: corrected in E3; unreliable (nan) when not bias_bounded.
        loss = float(t_real - 1.0) if bounded else float("nan")
        terms = [
            {"value_frac": loss, "err_frac": 0.0},
            {"value_frac": 0.0, "err_frac": 0.0},  # psf_model perturbation no-op
        ]
        total = combine_budget_quadrature(terms) if bounded else {"total_value_frac": float("nan"), "total_err_frac": 0.0}
        pos_thr = [_thr(rows, m, p) for p in ("real", "control1", "control2", "control3")]
        pos_thr = [x for x in pos_thr if np.isfinite(x)]
        sens = float(max(pos_thr) - min(pos_thr)) if len(pos_thr) > 1 else 0.0
        stat = _stat_err_frac(rows, m)
        v = method_verdict(
            total["total_value_frac"] if bounded else 0.0,
            sens, stat,
            bias_threshold=BIAS_THRESHOLD, bias_stable=True, bias_bounded=bounded,
        )
        verdicts[m] = v
        budget_rows.append({"method": m, "term": "throughput_loss", "value_frac": loss, "err_frac": 0.0,
                            "source": "injection_real_position", "note": "corrected in E3 by dividing by throughput"})
        budget_rows.append({"method": m, "term": "psf_model", "value_frac": 0.0, "err_frac": 0.0,
                            "source": "injection_psf_perturbation", "note": "perturbation is a no-op (flux-normalized PSF); term ~0/unmeasured"})
        budget_rows.append({"method": m, "term": "TOTAL", "value_frac": total["total_value_frac"], "err_frac": total["total_err_frac"],
                            "source": "quadrature", "note": ""})
        if bounded:
            sens_rows.append({"method": m, "axis": "position(real+3controls)", "range_frac": sens,
                              "note": "throughput spread across same-radius positions"})
            sens_rows.append({"method": m, "axis": "psf_fwhm_pm10", "range_frac": 0.0,
                              "note": "no-op: flux-normalized injection PSF"})

    with open(tables_dir / "g1_bias_budget.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "term", "value_frac", "err_frac", "source", "note"])
        w.writeheader(); w.writerows(budget_rows)
    with open(tables_dir / "g1_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "axis", "range_frac", "note"])
        w.writeheader(); w.writerows(sens_rows)

    qc = {
        "stage": "g1_extraction_validation",
        "run_id": run_id,
        "provisional": True,
        "inputs": {"g0_qc": "stage_g0_qc.json", "e4_throughput": "tables/injection_throughput_by_method.csv",
                   "controls": f"stages/{CONTROLS_FILES[cov_method]}"},
        "method_verdicts": verdicts,
        "bias_budget_table": "tables/g1_bias_budget.csv",
        "covariance": {
            "spectral_file": "stages/g1_channel_covariance.npz",
            "controls_method": cov_method,
            "controls_method_source": cov_method_source,
            "corr_length_channels_median": cov["corr_length_channels_median"],
            "corr_length_bootstrap_err": boot_err,
            "n_eff_over_n_median": n_eff_med,
            "rho_1_median": cov["rho_1_median"],
            "spatial_inflation_by_box": {str(k): v for k, v in spatial.items()},
            "spatial_inflation_method": "adjacent_channel_differences_6600_6800A_corner_60px",
            "spatial_inflation_p16_p84": {str(k): [espacial["p16"][k], espacial["p84"][k]] for k in spatial},
            "spatial_inflation_n_pairs": espacial["n_pairs"],
            "domain_note": "control covariance does NOT capture the companion-position halo systematic (that is the injection bias budget).",
        },
        "sensitivity_table": "tables/g1_sensitivity.csv",
        "impact_on_x10_chi2": {
            "status": "not_computed",
            "reason": "provisional; X10 chi2 recompute deferred (D1 verdict divergent_continuum).",
        },
        "open_issues": [
            {"issue": f"{n_ctrl} controls used; covariance/per-position bias still noisy; bootstrap error reported.", "priority": "major"},
            {"issue": "PSF-perturbation bias term is unmeasured (injection PSF is flux-normalized -> no-op); the PSF-model systematic of the budget is a placeholder 0.", "priority": "major"},
            {"issue": (
                ", ".join(sorted(m for m, v in verdicts.items() if v == "rejected")) or "none"
            ) + " throughput below bias-bounded threshold at the companion edge -> rejected as extraction methods for this source.", "priority": "major"},
        ],
    }
    (stage_dir / "stage_g1_qc.json").write_text(json.dumps(qc, indent=2))
    return qc


def main(argv=None):
    ap = argparse.ArgumentParser(description="G1 extraction-validation QC runner.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args(argv)
    qc = build_g1(args.run_id, project_root=args.project_root)
    print(json.dumps(qc["method_verdicts"]))
    print("corr_length_channels_median:", qc["covariance"]["corr_length_channels_median"])


if __name__ == "__main__":
    main()
