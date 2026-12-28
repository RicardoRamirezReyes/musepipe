"""Stage G2: measure the line catalog on the canonical X11 spectrum.

Additive (spec G2 §1.2): does NOT touch stage07 or H01–H03. Applies the generic
``musepipe.lines`` API to the standard spectrum product for the config line
catalog (default: the ~24 accretion lines of stage07) and writes a master table
+ QC. Significance for Halpha is reconciled against H01 (V3).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..config import load_run_config
from ..io import load_calibrated_controls, write_json
from ..lines import measure_catalog
from ..paths import RunPaths
from ..spectral import resolve_lsf_fwhm_A
from ..stages.stage07_accretion_lines import default_accretion_lines
from ..telluric_lines import AO_LASER_WINDOW_A, TELLURIC_BANDS, telluric_mask

TABLE_FIELDS = [
    "name", "rest_A", "family", "kind", "status", "label",
    "continuum_density", "continuum_density_err",
    "flux_direct", "flux_direct_err", "flux_fit", "flux_fit_err", "flux_fit_sigma_emp",
    "ew_A", "ew_err_A", "centroid_A", "centroid_err_A",
    "fwhm_obs_A", "fwhm_intrinsic_A", "fwhm_intrinsic_err_A", "asymmetry",
    "rv_kms", "rv_err_kms", "z_score", "flux_upper_limit_5sigma",
    # auditoria del 2026-11-18: el centro y la velocidad son los del ajuste; el primer momento, aparte
    "rv_source", "centroid_moment_A", "centroid_moment_err_A", "rv_moment_kms", "rv_moment_err_kms",
    # La escala empirica viaja en la tabla, no solo en el QC: `sigma_inflation`
    # por linea y por metodo es la metrica de salud que deja ver un salto entre
    # reducciones o entre metodos que no se explique por el procedimiento.
    "z_emp", "sigma_inflation", "sigma_inflation_applied", "fap_empirical", "n_controls",
    "min_resolvable_fap", "null_source",
    # spec G2 v4: el continuo de cada linea, la nula espectral y el limite al 99 %.
    "continuum_model", "sigma_inflation_spectral", "n_placebos",
    "flux_mf", "flux_mf_sigma_emp", "flux_upper_limit_99",
    "throughput_applied", "n_mc", "seed", "covariance_used",
    "line_window_A", "continuum_windows_A", "flags", "reason",
]

#: Espectros de control CALIBRADOS por metodo (los que D2 escribe junto al
#: objeto). Son las mismas 33 posiciones a la separacion del compañero que usan
#: C2-C6 y E1, procesadas igual: por eso sirven de distribucion nula.
_CALIBRATED_CONTROL_NPZ = {
    "aperture": "spec_calibrated_aperture_controls.npz",
    "optimal_ls": "spec_calibrated_optimal_ls_controls.npz",
    "optimal_psfsub": "spec_calibrated_optimal_psfsub_controls.npz",
    "psffit": "spec_calibrated_psffit_controls.npz",
    "sgf": "spec_calibrated_sgf_controls.npz",
    "lpm": "spec_calibrated_lpm_controls.npz",
}


def _load_controls(stage_dir, method, n_wave, *, object_path=None):
    """`(array (N, n_wave), procedencia)` o `(None, motivo)`. Nunca en silencio.

    Que FALTEN es un motivo blando: G2 lo dice y sigue con el error propagado.
    Que esten pero sin el sello de D2, o mas viejos que el objeto, NO lo es —
    seria volver a la escala que la v2 vino a arreglar, y ademas con la
    apariencia de haberla medido. `load_calibrated_controls` para en ese caso.
    """
    name = _CALIBRATED_CONTROL_NPZ.get(str(method))
    if name is None:
        return None, f"metodo {method!r} sin npz de controles declarado"
    path = Path(stage_dir) / name
    try:
        arr = np.atleast_2d(load_calibrated_controls(path, object_path=object_path))
    except FileNotFoundError:
        return None, f"{name} no esta en el run"
    except ValueError:
        return None, f"{name} no trae espectros de control"
    if arr.shape[1] != int(n_wave):
        return None, f"{name} tiene {arr.shape[1]} canales y el objeto {n_wave}"
    return arr, name


def stage_g2_paths(run_id, project_root=None):
    root = Path(project_root or Path.cwd()).resolve()
    p = RunPaths.from_project_root(run_id, root)
    return {
        "paths": p,
        "spectrum_fits": p.stage_dir / "spec_final_object.fits",
        "stage00q_qc_json": p.stage_dir / "stage00q_qc.json",
        "stage_x11_qc_json": p.stage_dir / "stage_x11_qc.json",
        "stage_g1_qc_json": p.stage_dir / "stage_g1_qc.json",
        "stage_h01_qc_json": p.stage_dir / "stage_h01_qc.json",
        "table_csv": p.table_dir / "g2_line_measurements.csv",
        "qc_json": p.stage_dir / "stage_g2_qc.json",
    }


def _read_optional(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _load_spectrum(path):
    with fits.open(path) as h:
        sp = h["SPECTRUM"].data
        wave = np.asarray(sp["wave_A"], float)
        flux = np.asarray(sp["flux"], float)
        cols = sp.columns.names
        # El peso de las medidas de línea es el error estadístico (`flux_err_stat`), como en E1/E3: el término
        # multiplicativo de la PSF de `flux_err_total` también cae sobre la propia línea y no es ruido (auditoría
        # del 2026-11-18). Un espectro que no viene de D2 no lo tiene y usa `flux_err`.
        error_column = "flux_err_stat" if "flux_err_stat" in cols else "flux_err"
        ferr = np.asarray(sp[error_column], float)
        flags = np.asarray(sp["flags"], int) if "flags" in cols else np.zeros(wave.size, int)
    return wave, flux, ferr, flags, error_column


#: cuanto puede separarse el knob declarado de la medida de A4/M2 antes de que G2
#: levante un issue. No es una tolerancia fisica: es "el numero declarado y el
#: medido describen el mismo cubo o no".
LSF_DECLARED_VS_M2_TOL = 0.01


def _lsf_de_a4(qc00):
    """La LSF que A4/M2 mide, o `None` si este run no la tiene.

    Se pregunta al resolutor compartido con un config VACIO para que solo pueda
    contestar con la medida.
    """
    try:
        return resolve_lsf_fwhm_A(qc00, {})
    except RuntimeError:
        return None


def _resolve_lsf(cfg, qc00):
    """FWHM de la LSF para G2, por el resolutor compartido, y su aviso.

    Devuelve `(valor, procedencia, issue|None)`. G2 tenia el **tercer** buscador
    privado del proyecto y no acertaba ninguna de las dos claves que A4 escribe
    (`m2_lsf.lsf_fwhm_at_halpha_A`, con `status` "yellow" y no "ok"), asi que su
    rama de medida no podia dispararse nunca y **siempre** caia al config
    anunciandolo como «A4 M2 unavailable». En tres de los cuatro runs eso no se
    veia porque el config llevaba a mano el valor de M2; en el canonico de
    ROXs 12 b declaraba 2.383 A -medido en julio de 2026- contra los 2.2849 que
    su propio A4 mide desde el 2026-08-25.

    El orden lo pone `resolve_lsf_fwhm_A`: **el declarado gana sobre el medido**,
    que es la convencion del proyecto (igual que `resolve_flux_unit` y
    `_wavelength_frame`) para que un run pueda congelar el numero que publico.
    Lo que aqui se anade es que, si el declarado se separa de la medida, se
    **dice**: hasta ahora un config de otra cosecha entraba en silencio.
    """
    value, source = resolve_lsf_fwhm_A(qc00, cfg, stage_key="g2_lsf_fwhm_A")
    medido = _lsf_de_a4(qc00)
    if medido is None:
        return value, source, {
            "issue": f"LSF from {source}; A4 M2 is not measured in this run (spec §2.3 would stop). Provisional.",
            "priority": "major",
        }
    if source.startswith("config.") and abs(value / medido[0] - 1.0) > LSF_DECLARED_VS_M2_TOL:
        return value, source, {
            "issue": (f"Declared LSF {source}={value:.4f} A differs by "
                      f"{100.0 * (value / medido[0] - 1.0):+.2f} pct from A4/M2 "
                      f"({medido[1]}={medido[0]:.4f} A): the declared value wins by convention, "
                      "but one of the two describes another vintage of this run."),
            "priority": "major",
        }
    return value, source, None


def _empirical_scale_block(measurements, control_source):
    """Resumen de la escala empirica: de donde sale y cuanto se mueve.

    Se publica la MEDIANA y el rango entre lineas, no un numero suelto: lo que
    hace util a esta metrica es su estabilidad, y para verla hace falta la
    dispersion. `lines_without_scale` no puede quedarse en cero por descuido —
    una linea sin controles esta etiquetada con otra vara de medir.
    """
    con = [m for m in measurements if m.null_source not in ("", "none")
           and np.isfinite(m.sigma_inflation)]
    infl = np.asarray([m.sigma_inflation for m in con], dtype=np.float64)
    sin_escala = [m.name for m in measurements
                  if m.status != "not_measurable" and m.null_source in ("", "none")]
    block = {
        "source": str(control_source),
        "applied": bool(len(con) > 0),
        "n_lines_with_scale": int(len(con)),
        "lines_without_scale": sin_escala,
        "n_controls": int(con[0].n_controls) if con else 0,
        "min_resolvable_fap": float(con[0].min_resolvable_fap) if con else None,
        "note": (
            "sigma_inflation = cuantil 99 empirico de los controles / z gaussiano 99. "
            "Es el factor por el que el error propagado canal a canal subestima la "
            "dispersion real de ESTA medida. Las etiquetas detected/marginal/upper_limit "
            "usan los mismos umbrales 5/3 de la spec, pero sobre z_emp = z/sigma_inflation."
        ),
    }
    if infl.size:
        block.update({
            "inflation_median": float(np.median(infl)),
            "inflation_min": float(np.min(infl)),
            "inflation_max": float(np.max(infl)),
            "inflation_p16_p84": [float(np.percentile(infl, 16)), float(np.percentile(infl, 84))],
        })
    return block


#: --- spec G2 v4 ---
#: por encima de esta lambda las bandas de TiO/VO dominan el espectro de un M tardio y la
#: recta de la v1 no las sigue: el continuo es plantilla x polinomio de grado 2.
TEMPLATE_CONTINUUM_MIN_A = 7000.0
#: margenes de los placebos: a 6 A de una banda telurica fuerte, a 50 A del hueco del laser.
PLACEBO_TELLURIC_PAD_A = 6.0
PLACEBO_LASER_PAD_A = 50.0


def _resolve_continuum_template(cfg, wave, lsf_fwhm):
    """La plantilla del continuo del rojo que declara el run, preparada como en G3.

    Devuelve `(flujo en la malla del dato, bloque para el QC)`, o `(None, bloque con
    el motivo)` si el run no la declara. Declararla y que no exista es un ERROR, no
    un aviso: un knob que no se puede cumplir no se sustituye en silencio.
    """
    decl = cfg.get("g2_continuum_template")
    if not decl:
        return None, {"declared": None,
                      "reason": "g2_continuum_template not declared: red lines use the straight line of v1"}
    from ..models.libraries import data_frame
    from ..models.prep import prepare_template_base
    from ..models.template_fit import declared_prep_kwargs
    from .stage_g3_template_fit import _build_libraries

    lib_name, obj_name = str(decl["library"]), str(decl["object"])
    libs = {lib.name: lib for lib in _build_libraries(cfg)}
    if lib_name not in libs:
        raise RuntimeError(f"g2_continuum_template: library {lib_name!r} is not in "
                           f"g3_template_libraries ({sorted(libs)}).")
    lib = libs[lib_name]
    for code, path, meta in lib.entries():
        if meta.get("object") != obj_name:
            continue
        tmpl = lib.load_entry(code, path, meta)
        frame = data_frame(cfg)
        flux, mismatch = prepare_template_base(tmpl, wave, lsf_fwhm_A=float(lsf_fwhm),
                                               **declared_prep_kwargs(tmpl, frame))
        info = {"declared": {"library": lib_name, "object": obj_name},
                "spt": tmpl.meta.get("spt"), "citation": tmpl.meta.get("citation"),
                "source_npz": tmpl.meta.get("source_npz"),
                "declared_resolution_R": tmpl.meta.get("declared_resolution_R"),
                "data_wave_frame": frame, "lsf_fwhm_A": float(lsf_fwhm),
                "resolution_mismatch": bool(mismatch)}
        return np.asarray(flux, dtype=np.float64), info
    raise RuntimeError(f"g2_continuum_template: library {lib_name!r} has no entry with object {obj_name!r}.")


def _spectral_scale_block(measurements):
    """Resumen de la nula espectral entre lineas (spec G2 v4 §6)."""
    con = [m for m in measurements if np.isfinite(m.sigma_inflation_spectral)]
    infl = np.asarray([m.sigma_inflation_spectral for m in con], dtype=np.float64)
    block = {
        "n_lines_with_spectral_null": int(len(con)),
        "lines_without_spectral_null": [m.name for m in measurements
                                        if m.status != "not_measurable"
                                        and not np.isfinite(m.sigma_inflation_spectral)],
        "lines_where_spectral_dominates": [m.name for m in measurements
                                           if "spectral_null_dominates" in m.flags],
        "n_placebos_min_max": ([int(min(m.n_placebos for m in con)), int(max(m.n_placebos for m in con))]
                               if con else None),
    }
    if infl.size:
        block.update({
            "inflation_median": float(np.median(infl)),
            "inflation_min": float(np.min(infl)),
            "inflation_max": float(np.max(infl)),
            "inflation_p16_p84": [float(np.percentile(infl, 16)), float(np.percentile(infl, 84))],
        })
    return block


#: Veredictos de E1 compatibles con cada estado de Hα en G2 (spec G2 v3, §V3).
#: `marginal` (3 <= z < 5 a λ fija) no tiene par en E1: es local, y `candidate`
#: exige una FAP global < 0.01 tras buscar en ±500 km/s y en tres plantillas. Una
#: misma señal de ~3σ cae a un lado u otro de cada umbral (ROXs 42B b, 2026-09-22:
#: G2 z = 3.09, E1 z = 2.97 y FAP 0.011), así que `marginal` convive con
#: `candidate` y con `non_detection`. La contradicción que V3 vigila sigue
#: disparando: detectada frente a no detección, y límite frente a detección.
V3_COMPATIBLE = {
    "detected": ("detection",),
    "marginal": ("candidate", "non_detection"),
    "upper_limit": ("non_detection",),
    "not_measurable": ("non_detection",),
}


def halpha_reconciliation_v3(g2_status, h01_verdict):
    """El chequeo V3: si el estado de Hα en G2 y el veredicto de E1 pueden convivir."""
    compatibles = V3_COMPATIBLE.get(str(g2_status), ())
    return {
        "g2_halpha_status": str(g2_status),
        "h01_verdict": str(h01_verdict),
        "consistent": bool(str(h01_verdict) in compatibles),
        "compatible_h01_verdicts": list(compatibles),
        "rule": "spec_G2_v3",
    }


def compute_stage_g2(cfg, paths):
    qc00 = _read_optional(paths["stage00q_qc_json"])
    x11 = _read_optional(paths["stage_x11_qc_json"]) or {}
    g1 = _read_optional(paths["stage_g1_qc_json"]) or {}
    h01 = _read_optional(paths["stage_h01_qc_json"]) or {}

    wave, flux, ferr, flags, error_column = _load_spectrum(paths["spectrum_fits"])
    lsf_fwhm, lsf_source, lsf_issue = _resolve_lsf(cfg, qc00)
    catalog = cfg.get("g2_line_catalog", default_accretion_lines())
    vsys = float(cfg.get("h03_rv_sys_kms", cfg.get("h01_rv_sys_kms", 0.0)))
    wl_cal_err = float(cfg.get("g2_wl_cal_err_kms", 0.0))
    canonical = str(x11.get("canonical_method", cfg.get("x11_canonical_method", "psffit")))
    throughput, throughput_source = _resolve_throughput(cfg, paths, canonical)
    n_mc = int(cfg.get("g2_n_mc", 500))
    seed = int(cfg.get("g2_seed", 0))

    open_issues = []
    if lsf_issue is not None:
        open_issues.append(lsf_issue)
    if wl_cal_err == 0.0:
        open_issues.append({"issue": "Wavelength-calibration RV error unavailable (A4 M1); RV errors omit the λ-cal term.", "priority": "major"})
    if "default" in throughput_source:
        open_issues.append({"issue": "Canonical throughput not found (E4); upper limits use throughput=1.0 (uncorrected).", "priority": "major"})

    # La escala de deteccion sale de los MISMOS controles que usan C2-C6 y E1.
    # Sin ellos G2 etiquetaria contra el sigma propagado canal a canal, que a la
    # separacion del compañero subestima la dispersion real (E1 la mide ~18x en
    # psffit sobre este cubo) y convierte residuos de halo en "detecciones".
    controls, control_source = _load_controls(
        paths["spectrum_fits"].parent, canonical, wave.size,
        object_path=paths["spectrum_fits"],
    )
    if controls is None:
        open_issues.append({
            "issue": (f"Sin espectros de control ({control_source}): las etiquetas salen del "
                      "sigma PROPAGADO, que subestima la dispersion real de la medida. "
                      "`detected` aqui no es comparable con el veredicto de E1."),
            "priority": "blocking"})

    # --- spec G2 v4: continuo de plantilla en el rojo y nula espectral ---
    t_min = float(cfg.get("g2_template_continuum_min_A", TEMPLATE_CONTINUUM_MIN_A))
    half = float(cfg.get("g2_template_fit_half_A", 60.0))
    template, template_info = _resolve_continuum_template(cfg, wave, lsf_fwhm)
    fuertes = [b for b in TELLURIC_BANDS if b["severity"] == "strong"]
    placebo_excl = tuple((b["lo_A"], b["hi_A"], PLACEBO_TELLURIC_PAD_A) for b in fuertes) + (
        (AO_LASER_WINDOW_A[0], AO_LASER_WINDOW_A[1], PLACEBO_LASER_PAD_A),)
    rojas = [ln for ln in catalog if float(ln["wave_A"]) >= t_min]
    if template is None and rojas:
        open_issues.append({
            "issue": (f"{len(rojas)} lines at >= {t_min:.0f} A are measured against a straight line over the "
                      "molecular bands of the photosphere (no g2_continuum_template declared): their "
                      "fluxes include band structure."),
            "priority": "major"})

    measurements = measure_catalog(
        wave, flux, ferr, catalog, lsf_fwhm_A=lsf_fwhm, vsys_kms=vsys,
        wl_cal_err_kms=wl_cal_err, throughput=throughput, n_mc=n_mc, seed=seed,
        bad_flags=(flags != 0),
        control_fluxes=controls,
        null_source=str(control_source),
        continuum_template=template,
        template_name=str((template_info.get("declared") or {}).get("object", "template")),
        template_min_A=t_min, template_half_A=half,
        template_exclude_mask=telluric_mask(wave, severities=("strong",)),
        spectral_null=bool(cfg.get("g2_spectral_null", True)),
        placebo_exclude_ranges=placebo_excl,
    )
    if template is None:
        for m in measurements:
            if m.rest_A >= t_min and m.status != "not_measurable":
                m.flags = tuple(m.flags) + ("linear_continuum_over_molecular_bands",)

    # RV weighted over detected lines
    det = [m for m in measurements if m.status == "detected" and np.isfinite(m.rv_kms) and m.rv_err_kms > 0]
    if det:
        w = np.array([1.0 / m.rv_err_kms ** 2 for m in det])
        rvw = float(np.sum(w * np.array([m.rv_kms for m in det])) / np.sum(w))
        rvw_err = float(1.0 / np.sqrt(np.sum(w)))
    else:
        rvw, rvw_err = None, None

    counts = {s: sum(1 for m in measurements if m.status == s)
              for s in ("detected", "marginal", "upper_limit", "not_measurable")}

    # V3: Halpha category vs H01
    ha = next((m for m in measurements if abs(m.rest_A - 6562.8) < 1.0), None)
    h01_verdict = ((h01.get("verdict") or {}).get("verdict"))
    v3 = None
    if ha is not None and h01_verdict is not None:
        v3 = halpha_reconciliation_v3(ha.status, h01_verdict)
        if not v3["consistent"]:
            open_issues.append({"issue": f"V3: G2 Halpha status {ha.status!r} vs H01 {h01_verdict!r} — two statistics on the same data disagree.", "priority": "blocking"})

    template_info.update({
        "template_min_A": t_min, "fit_half_A": half, "poly_degree": 2,
        "excluded_telluric_bands": [b["name"] for b in fuertes],
        "lines_by_model": {modelo: [m.name for m in measurements if m.continuum_model == modelo]
                           for modelo in sorted({m.continuum_model for m in measurements})},
    })
    empirical = _empirical_scale_block(measurements, control_source)
    empirical["spectral"] = _spectral_scale_block(measurements)

    qc = {
        "stage": "g2_measure_lines", "run_id": str(cfg["run_id"]), "provisional": True,
        "rule": "spec_G2_v4",
        "input_spectrum": {"file": str(paths["spectrum_fits"].name), "method": canonical,
                           "error_column": error_column},
        "lsf_source": lsf_source, "lsf_fwhm_A": lsf_fwhm,
        "covariance_used": "none",  # per-line MC used independent errors in this provisional run
        # --- escala empirica: el diagnostico, no solo el criterio ---
        # `sigma_inflation` mide cuanto subestima el error propagado. Su valor
        # absoluto interesa menos que su ESTABILIDAD: entre lineas, entre
        # metodos y entre reducciones deberia moverse poco. Un salto que no se
        # explique por lo que se ha cambiado a proposito apunta a la reduccion,
        # no a la fisica, y por eso se publica por linea en la tabla.
        "empirical_scale": empirical,
        "continuum_model": template_info,
        "catalog_n": len(catalog),
        "n_detected": counts["detected"], "n_marginal": counts["marginal"],
        "n_upper_limit": counts["upper_limit"], "n_not_measurable": counts["not_measurable"],
        "rv_weighted_kms": {"value": rvw, "err": rvw_err, "n_lines": len(det)},
        "mc": {"n": n_mc, "seed": seed}, "throughput_applied": throughput, "throughput_source": throughput_source,
        "halpha_reconciliation_v3": v3,
        "open_issues": open_issues,
    }
    # Cambio 9 de la re-corrida final (autor, 20-12: «q de E4r en G2 y G3»): con E4r, el error del throughput
    # (T (+) q: el borron medido en el rojo y supuesto igual en Halpha) va en cuadratura con el del flujo de Halpha.
    # Sin E4r, el QC no cambia.
    t_err_frac, t_err_source = _resolve_throughput_err(cfg, paths, canonical)
    if t_err_frac is not None:
        qc["throughput_err_frac"] = t_err_frac
        qc["throughput_err_source"] = t_err_source
        qc["halpha_flux_err_total"] = halpha_flux_err_total(ha, t_err_frac, t_err_source)
    return measurements, qc


def halpha_flux_err_total(ha, throughput_err_frac, source):
    """El error total del flujo de Halpha del ajuste: el del ajuste (+) el relativo del throughput × el flujo.

    El throughput NO divide a `flux_fit` (solo a las cotas), pero su error es el de la correccion que C2 ya hizo
    al dividir por R: entra igual en el flujo detectado. Sin Halpha o sin un `flux_fit` finito, `None` en los
    numeros y el motivo.
    """
    out = {"throughput_err_frac": float(throughput_err_frac), "throughput_err_source": source,
           "rule": "flux_fit_err (+) throughput_err_frac * |flux_fit| (cambio 9; autor 20-12: q de E4r en G2 y G3)"}
    flux = float(getattr(ha, "flux_fit", np.nan)) if ha is not None else np.nan
    err = float(getattr(ha, "flux_fit_err", np.nan)) if ha is not None else np.nan
    if not (np.isfinite(flux) and np.isfinite(err)):
        out.update(status=None if ha is None else ha.status, flux_fit=None, flux_fit_err=None, flux_fit_err_sys=None,
                   flux_fit_err_total=None, reason="no Halpha, or its Gaussian fit has no finite flux and error")
        return out
    sys_abs = float(throughput_err_frac) * abs(flux)
    out.update(status=ha.status, flux_fit=flux, flux_fit_err=err, flux_fit_err_sys=sys_abs,
               flux_fit_err_total=float(np.hypot(err, sys_abs)), reason=None)
    return out


def _resolve_throughput_err(cfg, paths, method):
    """`(error relativo, fuente)` del throughput que lleva el flujo; `(None, None)` si no sale de E4r.

    Solo E4r da un error que corresponde al flujo detectado (T (+) q, decision del autor del 19-12 para E3 y del
    20-12 para G2 y G3); con `g2_throughput` declarado o con el throughput de E4, nada cambia.
    """
    if cfg.get("g2_throughput") is not None:
        return None, None
    from .stage_h04r_response_injection import (
        apply_to_methods as _e4r_methods,
        load_response_throughput,
        stage_h04r_paths,
    )

    if method not in _e4r_methods(cfg):
        return None, None
    _filas, qc4r = load_response_throughput(
        stage_h04r_paths(cfg["run_id"], cfg.get("project_root") or paths["paths"].project_root), method)
    per = ((qc4r.get("throughput") or {}).get("per_method_at_snr5") or {}).get(method) or {}
    t, err = per.get("throughput"), per.get("err")
    if t is None or err is None or not (float(t) > 0 and np.isfinite(float(err)) and float(err) >= 0):
        raise RuntimeError(f"stage_h04r_qc.json no trae throughput y err finitos para {method!r}: {per!r}")
    return float(err) / float(t), "stage_h04r_qc.per_method_at_snr5: err / throughput (err = T (+) q)"


def _resolve_throughput(cfg, paths, method):
    if cfg.get("g2_throughput") is not None:
        return float(cfg["g2_throughput"]), "config.g2_throughput"
    # Cambio 5 de la re-corrida final: con `h04r_apply_to_methods`, el de E4r (la linea con la fuente de R). Sin E4r,
    # o si no paso, error: nunca el de E4 en silencio.
    from .stage_h04r_response_injection import (
        apply_to_methods as _e4r_methods,
        load_response_throughput,
        stage_h04r_paths,
    )

    if method in _e4r_methods(cfg):
        _filas, qc4r = load_response_throughput(
            stage_h04r_paths(cfg["run_id"], cfg.get("project_root") or paths["paths"].project_root), method)
        per = ((qc4r.get("throughput") or {}).get("per_method_at_snr5") or {}).get(method) or {}
        if per.get("throughput") is None or not float(per["throughput"]) > 0:
            raise RuntimeError(f"stage_h04r_qc.json no trae un throughput positivo para {method!r}.")
        return float(per["throughput"]), "stage_h04r_qc.per_method_at_snr5"
    h04 = _read_optional(paths["paths"].stage_dir / "stage_h04_qc.json") or {}
    per = ((h04.get("throughput") or {}).get("per_method_at_snr5") or {}).get(method) or {}
    if per.get("throughput") is not None and float(per["throughput"]) > 0:
        return float(per["throughput"]), "stage_h04_qc.per_method_at_snr5"
    return 1.0, "default_1.0(E4 throughput unavailable)"


def write_stage_g2(measurements, qc, paths):
    paths["paths"].ensure_base_dirs()
    with paths["table_csv"].open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for m in measurements:
            w.writerow(m.to_row())
    write_json(paths["qc_json"], qc, indent=1, default=str)
    return {"table": paths["table_csv"], "qc_json": paths["qc_json"]}


def run_stage_g2(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    rc = load_run_config(run_id, project_root=project_root, allow_run_id_mismatch=allow_run_id_mismatch)
    cfg = dict(rc.config)
    if overrides:
        cfg.update(overrides)
    cfg["run_id"] = rc.run_id
    cfg["project_root"] = str(rc.paths.project_root)
    paths = stage_g2_paths(cfg["run_id"], project_root=cfg["project_root"])
    measurements, qc = compute_stage_g2(cfg, paths)
    written = write_stage_g2(measurements, qc, paths)
    return {"config": cfg, "paths": paths, "qc": qc, "written": written}


__all__ = ["compute_stage_g2", "run_stage_g2", "stage_g2_paths", "TABLE_FIELDS"]
