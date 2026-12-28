"""Stage G3 (accretion slice): multiline L_acc + Mdot from G2 measurements.

Library-agnostic part of G3 (spec §3.5): consumes the G2 line table and the
config L_acc–L_line relations (with citation) + the config M/R; the template /
atmosphere / evolutionary-track fits (§3.2–§3.4) are DEFERRED (`pending_libraries`,
gated by the §8.1 human checkpoint) and appear as not_constrained rows. Every
row carries a dependency label (§1.1).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from ..config import load_run_config
from ..constants import MSUN_OVER_MJUP, RJUP_CM, RSUN_CM
from ..io import flux_unit_cgs, read_stage00q_qc, write_json
from ..models import validate_label
from ..models.accretion import combine_accretion, line_lacc, mdot_mc
from ..models.extinction import CCMExtinction
from ..paths import RunPaths


def template_libraries_label(cfg):
    """Las bibliotecas de plantillas, LEÍDAS de su PROVENANCE.json.

    ``g3_template_family`` es una cadena de config y se quedó vieja (en
    ROXs42Bb_realigned decía «Luhman/Bonnefoy young M-L [deferred]» contra el
    D1, que es Manara): el mismo fallo que tuvo la de BT-Settl (``9dbb3d4``).
    Sin biblioteca en disco se devuelve lo declarado, marcado como tal.
    """
    from ..models.libraries import read_provenance, template_library_entries
    from ..models.manifest import library_root

    try:
        root = library_root(cfg, project_root=cfg.get("project_root"))
    except RuntimeError:
        root = None
    out = {}
    for entry in template_library_entries(cfg):
        prov = read_provenance(root / entry["subdir"]) if root is not None else None
        if prov is not None and prov.get("citation"):
            out[entry["name"]] = prov["citation"]
    if out:
        return out
    return {"declared_in_config_not_verified": cfg.get("g3_template_family")}


def mr_citation(cfg) -> str:
    """La fuente de la masa y el radio del config, en corto («Xuan et al. 2024»).

    Se escribía fija como «Bowler+2017» en las filas y en los pares de
    consistencia, también en ROXs 42B b (masa de Currie) y después de adoptar
    Xuan et al. 2024 para los dos (2026-10-14). Se corta en el primer paréntesis
    o dos puntos de ``h03_mass_source``/``h03_radius_source``.
    """
    citas = []
    for key in ("h03_mass_source", "h03_radius_source"):
        texto = str(cfg.get(key) or "").strip()
        for sep in (" (", ":"):
            texto = texto.split(sep, 1)[0]
        texto = texto.strip()
        if texto and texto not in citas:
            citas.append(texto)
    return "; ".join(citas) or "config (source not declared)"


TABLE_FIELDS = [
    "property", "value", "err_stat_lo", "err_stat_hi", "err_sys", "unit", "label",
    "data_used", "method", "assumptions", "calibrations_citations", "validity_range",
    "limitations", "depends_on", "mc_seed",
]


def stage_g3_paths(run_id, project_root=None):
    root = Path(project_root or Path.cwd()).resolve()
    p = RunPaths.from_project_root(run_id, root)
    return {
        "paths": p,
        "g2_table": p.table_dir / "g2_line_measurements.csv",
        "stage_g2_qc_json": p.stage_dir / "stage_g2_qc.json",
        "stage_h03_qc_json": p.stage_dir / "stage_h03_qc.json",
        "table_csv": p.table_dir / "g3_physical_properties.csv",
        "qc_json": p.stage_dir / "stage_g3_qc.json",
        "rows_derived_json": p.stage_dir / "g3_rows_derived.json",
    }


def _ajuste_atmosferico_utilizable(stage_dir):
    """`(utilizable, motivo)` del ajuste de atmosferas que dejo el G3 real.

    Los productos derivados (`g3_rows_derived.json`) salen de ese ajuste. Si el
    ajuste fallo sus condiciones de parada, su masa y su radio NO son medidas y
    esta rodaja no puede preferirlos a los del config: en ROXs 12 b eso movia el
    Mdot publicado un 31 % y le cambiaba el veredicto a G4, con rc=0 y sin aviso.

    El veredicto lo estampa `stage_g3_assemble._sella_ajuste_atmosferico` en
    `g3_atmo_fit_qc.json`, que es un fichero aparte y que esta etapa no
    sobrescribe. Un QC viejo sin el sello se trata como NO utilizable: quien no
    dice que paso sus gates, no los paso que se sepa.
    """
    if stage_dir is None:
        return True, "sin stage_dir; no se puede comprobar"
    path = Path(stage_dir) / "g3_atmo_fit_qc.json"
    if not path.exists():
        return True, "no hay ajuste de atmosferas en este run"
    try:
        qc = json.loads(path.read_text())
    except (OSError, ValueError):
        return False, f"{path.name} ilegible"
    if "usable_for_downstream" not in qc:
        return False, (f"{path.name} sin el sello `usable_for_downstream` "
                       "(producto anterior al sello); no consta que pasara sus gates")
    if qc["usable_for_downstream"]:
        return True, "el ajuste paso sus condiciones de parada"
    return False, "el ajuste fallo sus condiciones de parada: " + "; ".join(qc.get("stops") or [])


def _own_mr_from_derived(path):
    """Load own (mass_msun, mass_err, radius_rsun, radius_err) from the WP-9
    derived rows (mass in M_Jup, radius in R_Jup), or None if unavailable."""
    if not path.exists():
        return None
    try:
        rows = json.loads(path.read_text())
        m = next(r for r in rows if r["property"] == "mass")
        rr = next(r for r in rows if r["property"] == "radius")
        mass_mjup = float(m["value"])
        rad_rjup = float(rr["value"])
        if not (np.isfinite(mass_mjup) and np.isfinite(rad_rjup)):
            return None
        m_err_mjup = 0.5 * (float(m.get("err_stat_lo") or 0.0) + float(m.get("err_stat_hi") or 0.0))
        r_err_rjup = 0.5 * (float(rr.get("err_stat_lo") or 0.0) + float(rr.get("err_stat_hi") or 0.0))
    except (StopIteration, KeyError, ValueError, TypeError):
        return None
    rjup_over_rsun = RJUP_CM / RSUN_CM
    return (mass_mjup / MSUN_OVER_MJUP, m_err_mjup / MSUN_OVER_MJUP,
            rad_rjup * rjup_over_rsun, r_err_rjup * rjup_over_rsun)


def _stage_dir(paths):
    """`stages/` del run, o None si quien llama monto un `paths` minimo."""
    run_paths = paths.get("paths") if hasattr(paths, "get") else None
    return getattr(run_paths, "stage_dir", None)


def _read_g2(path):
    rows = list(csv.DictReader(open(path)))
    def f(x):
        try: return float(x)
        except: return float("nan")
    return rows, f


def limite_halpha_de_e3(h03_qc, flux_unit):
    """El limite superior de Halpha que publica E3 (metodo canonico), en la unidad de G2, o None.

    Spec E3 v2 y v3: lo medido + 2.33 sigma (sigma = max(formal, controles) desde la v3), al 99 %,
    corregido por throughput. Es el limite que cita el paper. G3 usaba para una linea no detectada el
    5 sigma de integracion directa de G2, y el run de
    ROXs 42B b publicaba asi dos limites de Mdot: 5.2e-14 en E3 y 1.1e-13 aqui (auditoria del
    2026-10-20). Una deteccion (E3 `sensitivity`) no tiene limite: devuelve None.
    """
    if not h03_qc or h03_qc.get("product_kind") != "upper_limit":
        return None
    canon = h03_qc.get("canonical_method")
    fila = next((l for l in h03_qc.get("limits", []) if l.get("method") == canon), None)
    if fila is None or fila.get("f_lim_observed") in (None, ""):
        return None
    valor = float(fila["f_lim_observed"]) / float(flux_unit)
    return valor if np.isfinite(valor) and valor > 0 else None


def compute_stage_g3_accretion(cfg, paths):
    rows_g2, f = _read_g2(paths["g2_table"])
    mr_source, motivo_mr = "config", "no se evaluo (no hay rodaja combinada)"
    distance = float(cfg["h03_distance_pc"])
    av = float(cfg["h03_av"]); av_err = float(cfg.get("h03_av_err", 0.0))
    rv = float(cfg.get("h03_rv_extinction", 3.1))
    ext = CCMExtinction(rv=rv, citation=cfg.get("h03_extinction_law_citation", "Cardelli+1989"))
    # Knob -> QC de M3 (los flujos de G2 vienen del producto calibrado, cuya
    # escala absoluta la fijo M3): sin default silencioso, ver `io.flux_unit_cgs`.
    flux_unit = flux_unit_cgs(cfg, qc_m3=read_stage00q_qc(_stage_dir(paths)))
    mass = float(cfg["h03_companion_mass_msun"]); mass_err = float(cfg.get("h03_companion_mass_err_msun", 0.1 * mass))
    radius = float(cfg["h03_companion_radius_rsun"]); radius_err = float(cfg.get("h03_companion_radius_err_rsun", 0.15 * radius))
    seed = int(cfg.get("g3_seed", 0))

    # relations per line: config dict {line_name: {a,b,scatter_dex,citation,validity_range}};
    # default provides Halpha (Alcala+2017) from the H03 config keys.
    relations = dict(cfg.get("g3_lacc_relations", {}))
    relations.setdefault("Halpha", {
        "a": float(cfg.get("h03_lacc_lha_a", 1.13)), "b": float(cfg.get("h03_lacc_lha_b", 1.74)),
        "scatter_dex": float(cfg.get("h03_relation_scatter_dex", 0.30)),
        "citation": cfg.get("h03_lacc_lha_citation", "Alcala+2017"),
        "validity_range": cfg.get("h03_lacc_validity_range", "L_line calibration range"),
    })

    per_line, open_issues = [], []
    h03_path = paths.get("stage_h03_qc_json") if hasattr(paths, "get") else None
    h03_qc = json.loads(Path(h03_path).read_text()) if h03_path and Path(h03_path).exists() else {}
    limite_e3 = limite_halpha_de_e3(h03_qc, flux_unit)
    # Cambio 9 (autor, 20-12: «q de E4r en G2 y G3»): con E4r, G2 deja en su QC el error total del flujo de Halpha
    # (el del ajuste (+) T (+) q); aqui se propaga a L_acc y a Mdot. Sin ese bloque, nada cambia.
    g2_path = paths.get("stage_g2_qc_json") if hasattr(paths, "get") else None
    g2_qc = json.loads(Path(g2_path).read_text()) if g2_path and Path(g2_path).exists() else {}
    bloque_err = g2_qc.get("halpha_flux_err_total")
    for r in rows_g2:
        name = r["name"]
        rel = relations.get(name)
        if rel is None:
            continue
        status = r["status"]
        # Una linea no detectada da una cota: para Halpha, el limite superior de E3 (el del paper);
        # para las demas, el 5 sigma de integracion directa de G2. Una deteccion, el flujo del ajuste gaussiano
        # de anchura libre convolucionado con la LSF (decision del autor del 2026-11-20, auditoria T1): el
        # filtro de 1x LSF pierde ~16 % en una linea algo resuelta y la integracion directa depende de las
        # ventanas del continuo. Sin ajuste (una tabla anterior, o el ajuste fallo), la directa, y se dice.
        if status in ("upper_limit", "marginal") and name == "Halpha" and limite_e3 is not None:
            flux_val, fuente = limite_e3, "E3 99% upper limit (spec E3 v3)"
        elif status in ("upper_limit", "marginal"):
            flux_val, fuente = f(r["flux_upper_limit_5sigma"]), "G2 5-sigma direct integration"
        elif np.isfinite(f(r.get("flux_fit", ""))) and f(r.get("flux_fit", "")) > 0:
            flux_val, fuente = f(r["flux_fit"]), "G2 Gaussian fit (free width convolved with the LSF)"
        else:
            flux_val, fuente = f(r["flux_direct"]), "G2 direct integration (no profile fit)"
        if not np.isfinite(flux_val) or flux_val <= 0:
            continue
        a_lam = float(ext.a_lambda_over_av(f(r["rest_A"])))
        res = line_lacc(flux_val, distance_pc=distance, av=av, a_lambda_over_av=a_lam,
                        relation=rel, flux_unit_cgs=flux_unit)
        res.update({"name": name, "status": status, "l_acc_err_lsun": np.nan, "flux_source": fuente})
        if (name == "Halpha" and fuente.startswith("G2 Gaussian fit") and bloque_err
                and bloque_err.get("flux_fit_err_total") is not None):
            if not math.isclose(float(bloque_err["flux_fit"]), flux_val, rel_tol=1e-9):
                raise RuntimeError(
                    f"stage_g2_qc.json (halpha_flux_err_total.flux_fit = {bloque_err['flux_fit']}) y la tabla de G2 "
                    f"(flux_fit = {flux_val}) no son del mismo G2: corre G2 otra vez.")
            res.update(flux_frac_stat=float(bloque_err["flux_fit_err"]) / flux_val,
                       flux_frac_sys=float(bloque_err["flux_fit_err_sys"]) / flux_val,
                       flux_frac_total=float(bloque_err["flux_fit_err_total"]) / flux_val,
                       slope=float(rel["a"]))
        per_line.append(res)

    combined = combine_accretion(per_line)
    rows = []
    md_cfg = None

    def add(prop, value, label, *, unit="", data_used="", method="", assumptions="",
            cite="", validity="", limitations="", depends="", lo="", hi="", sys="", seed_v=""):
        assert validate_label(prop, label), f"invalid label {label} for {prop}"
        rows.append({"property": prop, "value": value, "err_stat_lo": lo, "err_stat_hi": hi,
                     "err_sys": sys, "unit": unit, "label": label, "data_used": data_used,
                     "method": method, "assumptions": assumptions, "calibrations_citations": cite,
                     "validity_range": validity, "limitations": limitations, "depends_on": depends,
                     "mc_seed": seed_v})

    # El peso de cada deteccion en la combinacion (el de `combine_accretion`: 1/scatter^2 en log), para saber cuanto
    # del error del flujo de Halpha llega a la L_acc combinada.
    detecciones = [q for q in per_line if q.get("status") == "detected" and np.isfinite(q.get("l_acc_lsun", np.nan))]
    peso_total = sum(1.0 / q["scatter_dex"] ** 2 for q in detecciones)
    propagado = None
    for q in detecciones:
        if q.get("flux_frac_total") is not None:
            w = (1.0 / q["scatter_dex"] ** 2) / peso_total
            propagado = {"line": q["name"], "flux_frac_stat": q["flux_frac_stat"], "flux_frac_sys": q["flux_frac_sys"],
                         "flux_frac_total": q["flux_frac_total"], "relation_slope": q["slope"],
                         "weight_in_combination": w, "flux_log_slope": w * q["slope"],
                         "source": "stage_g2_qc.halpha_flux_err_total (flux_fit_err (+) T (+) q of E4r)"}

    for p in per_line:
        if p.get("flux_frac_total") is not None:
            # L_acc ∝ F**a: el error relativo del flujo por la pendiente; estadistico (el del ajuste) y sistematico
            # (T (+) q de E4r) por separado, como deltas. La dispersion de la relacion sigue en `limitations`.
            add(f"l_acc_{p['name']}", p["l_acc_lsun"], "empirical_inference",
                unit="Lsun", data_used=p.get("flux_source", f"G2 {p['name']}"), method="Lacc-Lline relation",
                cite=p["citation"],
                limitations=f"scatter {p['scatter_dex']} dex; err_sys = T (+) q of E4r (blur assumed equal at Halpha)",
                depends="[lacc_relation, extinction, distance]",
                lo=p["slope"] * p["flux_frac_stat"] * p["l_acc_lsun"],
                hi=p["slope"] * p["flux_frac_stat"] * p["l_acc_lsun"],
                sys=p["slope"] * p["flux_frac_sys"] * p["l_acc_lsun"])
            continue
        add(f"l_acc_{p['name']}", p["l_acc_lsun"], "upper_limit" if p["status"] in ("upper_limit", "marginal") else "empirical_inference",
            unit="Lsun", data_used=p.get("flux_source", f"G2 {p['name']}"), method="Lacc-Lline relation",
            cite=p["citation"], limitations=f"scatter {p['scatter_dex']} dex", depends="[lacc_relation, extinction, distance]")

    if combined.get("l_acc_lsun") is not None:
        extra = {}
        if propagado is not None and combined["kind"] == "detection":
            s_comb = propagado["flux_log_slope"] * combined["l_acc_lsun"]
            extra = {"lo": s_comb * propagado["flux_frac_stat"], "hi": s_comb * propagado["flux_frac_stat"],
                     "sys": s_comb * propagado["flux_frac_sys"]}
        add("l_acc_combined", combined["l_acc_lsun"],
            "upper_limit" if combined["kind"] == "upper_limit" else "empirical_inference",
            unit="Lsun", data_used="G2 multiline", method=combined.get("rule", "compatibility_combined"),
            cite="Alcala+2017", limitations=f"from {combined.get('from_line', 'lines')}",
            depends="[lacc_relation, extinction, distance]", **extra)
        scatter = float(cfg.get("h03_relation_scatter_dex", 0.30))
        n_mc = int(cfg.get("g3_n_mc", 2000))
        utilizable, motivo_mr = _ajuste_atmosferico_utilizable(_stage_dir(paths))
        own = _own_mr_from_derived(paths["rows_derived_json"]) if utilizable else None
        if own is None and not utilizable and paths["rows_derived_json"].exists():
            open_issues.append({
                "issue": ("Hay `g3_rows_derived.json` de un G3 real, pero NO se usa su "
                          f"M,R: {motivo_mr}. Se cae a los M,R del config. Los valores "
                          "descartados no son medidas."),
                "priority": "major"})
        if own is not None:  # WP-9 derived M,R available -> use the object's own
            m_used, me_used, r_used, re_used = own
            depends = "[atmospheric_model, evolutionary_model, lacc_relation]"
            assumptions = "M,R from G3 derived chain (WP-9 MC p50)"
            mr_source = "g3_derived"
        else:
            m_used, me_used, r_used, re_used = mass, mass_err, radius, radius_err
            depends = "[atmospheric_model(deferred), evolutionary_model(deferred), lacc_relation]"
            assumptions = f"M,R from config ({mr_citation(cfg)}; deferred G3 tracks)"
            mr_source = "config"
        flujo_mc = ({"flux_frac_err": propagado["flux_frac_total"], "flux_log_slope": propagado["flux_log_slope"]}
                    if propagado is not None and combined["kind"] == "detection" else {})
        md = mdot_mc(combined["l_acc_lsun"], m_used, me_used, r_used, re_used,
                     scatter, n_mc=n_mc, seed=seed, **flujo_mc)
        # Un Mdot sacado de una L_acc que es cota es cota: antes se etiquetaba siempre
        # `empirical_inference`, y el G3 de ROXs 42B b (no detectado) presentaba su
        # Mdot como una medida (2026-09-26).
        add("mdot", md["p50"],
            "upper_limit" if combined["kind"] == "upper_limit" else "empirical_inference",
            unit="Msun/yr",
            data_used=f"l_acc_combined + {mr_source} M,R", method="Mdot=1.25 Lacc R/GM (MC)",
            assumptions=assumptions,
            cite=f"Alcala+2017; {mr_citation(cfg)}" if mr_source == "config" else "Alcala+2017",
            depends=depends,
            lo=md["p16"], hi=md["p84"], seed_v=seed)
        # V5 variant: always config M,R (same inputs as H03) for the consistency check
        md_cfg = mdot_mc(combined["l_acc_lsun"], mass, mass_err, radius, radius_err,
                         scatter, n_mc=n_mc, seed=seed)

    # deferred physical properties (pending external libraries, §8.1 checkpoint)
    for prop, label in (("spectral_type", "not_constrained"), ("teff", "not_constrained"),
                        ("a_v_spectral", "not_constrained"), ("radius", "not_constrained"),
                        ("l_bol", "not_constrained"), ("mass", "not_constrained"), ("age", "not_constrained")):
        add(prop, "", label, limitations="pending_libraries (BT-Settl / BHAC15+ATMO2020 / Luhman-Bonnefoy; §8.1 checkpoint)",
            method="deferred")
    open_issues.append({"issue": "Template/atmosphere/track fits deferred (pending_libraries; §8.1 checkpoint). Only the multiline accretion slice is computed.", "priority": "major"})

    # V5: Halpha consistency with H03
    h03 = json.loads(paths["stage_h03_qc_json"].read_text()) if paths["stage_h03_qc_json"].exists() else {}
    v5 = {"status": "not_checked"}
    ha = next((p for p in per_line if p["name"] == "Halpha"), None)
    if ha is not None:
        v5 = {"status": "computed", "g3_l_acc_halpha_lsun": ha["l_acc_lsun"],
              "g3_mdot_config_mr_p50": (md_cfg["p50"] if md_cfg else None),
              "note": "L_acc (and Mdot with config M,R) reproduce H03 under identical "
                      "inputs (same Alcala relation); H03 uses the same config M,R"}

    qc = {
        "stage": "g3_accretion", "run_id": str(cfg["run_id"]), "provisional": True,
        "libraries": {
            "atmosphere": cfg.get("g3_atmosphere_family", "BT-Settl (deferred)"),
            "tracks": cfg.get("g3_tracks_families", ["BHAC15", "ATMO2020"]),
            "templates": template_libraries_label(cfg),
            "accretion_relation": relations.get("Halpha", {}).get("citation"),
        },
        "n_lines_with_relation": len(per_line),
        "combined_accretion": combined,
        "mdot_p50_msun_yr": next((r["value"] for r in rows if r["property"] == "mdot"), None),
        # De donde salieron la M y la R con las que se calculo ese Mdot. Antes no
        # se decia, y `g3_derived` frente a `config` da un 31 % de diferencia.
        "mdot_mr_source": {"source": mr_source, "reason": motivo_mr},
        "halpha_h03_consistency_v5": v5,
        "halpha_flux_source": next((p.get("flux_source") for p in per_line if p["name"] == "Halpha"), None),
        "mc": {"seed": seed, "n": int(cfg.get("g3_n_mc", 2000))},
        "open_issues": open_issues,
    }
    if bloque_err is not None:
        # Cambio 9: solo con E4r (sin el bloque de G2, el QC de siempre). La variante V5 (M, R del config) no lleva
        # el termino del flujo: compara con H03 a igualdad de entradas.
        qc["halpha_flux_error_propagated"] = (propagado if propagado is not None else
                                              {"reason": "Halpha is not a detection measured by the G2 fit, or not "
                                                         "in the combination; nothing to propagate"})
    return rows, qc


def write_stage_g3(rows, qc, paths):
    paths["paths"].ensure_base_dirs()
    with paths["table_csv"].open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    write_json(paths["qc_json"], qc, indent=1, default=str)
    return {"table": paths["table_csv"], "qc_json": paths["qc_json"]}


def run_stage_g3_accretion(run_id=None, *, project_root=None, overrides=None, allow_run_id_mismatch=False):
    rc = load_run_config(run_id, project_root=project_root, allow_run_id_mismatch=allow_run_id_mismatch)
    cfg = dict(rc.config)
    if overrides:
        cfg.update(overrides)
    cfg["run_id"] = rc.run_id
    cfg["project_root"] = str(rc.paths.project_root)
    paths = stage_g3_paths(cfg["run_id"], project_root=cfg["project_root"])
    rows, qc = compute_stage_g3_accretion(cfg, paths)
    written = write_stage_g3(rows, qc, paths)
    return {"config": cfg, "paths": paths, "qc": qc, "written": written}


__all__ = ["compute_stage_g3_accretion", "run_stage_g3_accretion", "stage_g3_paths", "TABLE_FIELDS"]
