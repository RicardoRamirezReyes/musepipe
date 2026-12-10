#!/usr/bin/env python
"""La extinción que ajusta cada plantilla, por tipo espectral: la tabla que acompaña a la Fig. 5 del paper.

Solo lectura y fuera de la cadena. La Fig. 5 (`companion_type`) da, por biblioteca, el Δχ² del ajuste de plantillas
de G3 contra el tipo espectral. En ese ajuste A_V es libre en cada plantilla (eje `g3_atmo_av_axis` del run) junto
con la escala, y el producto de la etapa (`g3_template_fit.json`) guarda el Δχ² de cada subtipo pero solo el A_V de
la plantilla ganadora. Este script repite el ajuste con las funciones de la etapa
(`musepipe.stages.stage_g3_template_fit`), sin escribir nada en el run, y conserva de cada subtipo la plantilla de
menor χ² con su A_V. Da, por objeto, biblioteca y subtipo:

- A_V y Δχ² del ajuste nativo (un punto por canal, varianza × n/n_eff): los de la Fig. 5;
- χ²_ν y A_V de la misma plantilla en bins de 25 Å (`g3_gof_bin_channels`): la bondad de la Fig. 6.

Antes de dar nada comprueba que reproduce el producto del run: los mismos subtipos, el mismo Δχ² por subtipo, el
mismo tipo ganador con su A_V, y el mismo χ²_ν binado del ganador. Si no, para (el run es de otra versión del código
o de otras bibliotecas).

Con `--tex`, compara la tabla del paper (`tab:templates_av`: un bloque de filas por biblioteca, los dos objetos en
columnas, desde el subtipo `--desde`) con lo calculado, al redondeo impreso, con sus negritas (el mejor subtipo de
cada biblioteca) y sus «≥» (A_V en el extremo superior del eje); sale con 1 si no coincide. El informe trae las
filas en LaTeX.

uso (desde un worktree, con la raíz que tiene `runs/`):

    python scripts/plantillas_av_por_tipo.py --project-root RAIZ_CON_RUNS \\
        [--desde M5] [--tex paper/main.tex] [--json salida.json] [--md salida.md]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musepipe.config import load_run_config  # noqa: E402
from musepipe.constants import spt_code  # noqa: E402
from musepipe.models.extinction import CCMExtinction  # noqa: E402
from musepipe.models.libraries import data_frame  # noqa: E402
from musepipe.models.observed import DEFAULT_BIN_CHANNELS, fit_spectrum, load_fit_inputs  # noqa: E402
from musepipe.models.template_fit import fit_templates  # noqa: E402
from musepipe.stages import stage_g3_template_fit as g3  # noqa: E402

#: las bibliotecas en el orden de las columnas de la tabla del paper, con su nombre allí.
BIBLIOTECAS = [("templates_young", "Young"), ("templates_young_lateM_xshooter", "Young late-M"),
               ("templates_xshyne_L_xshooter", "X-SHYNE"), ("templates_field", "Field")]
TOL_DCHI2 = 1e-6     # relativa, contra el producto del run


def runs_del_paper(root):
    """{slug: (run del paper, nombre)} de `targets/*.json`, en el orden de `paper.order`."""
    fichas = [json.loads(f.read_text()) for f in sorted((Path(root) / "targets").glob("*.json"))]
    fichas = sorted((d for d in fichas if "paper" in d), key=lambda d: d["paper"].get("order", 0))
    return {d["slug"]: (d["paper"]["run"], d["paper"].get("display", d["slug"])) for d in fichas}


def ajusta_run(run, project_root):
    """El ajuste de plantillas de G3 del run, biblioteca a biblioteca, con el A_V de cada subtipo.

    Devuelve {biblioteca: dict(filas=[...], mejor=..., umbral=...)}; cada fila: spt, spt_code, object, av, chi2,
    dchi2 (nativo), chi2_red_25A y av_25A (la misma plantilla en bins)."""
    rc = load_run_config(run, project_root=project_root)
    cfg = dict(rc.config)
    cfg["run_id"], cfg["project_root"] = rc.run_id, str(rc.paths.project_root)
    paths = g3.stage_g3_template_fit_paths(cfg["run_id"], project_root=cfg["project_root"])
    producto = json.loads(paths["fit_json"].read_text())
    lsf = float(cfg["h01_lsf_fwhm_A"])
    av_axis = g3._axis(cfg["g3_atmo_av_axis"])
    ext = CCMExtinction(rv=float(cfg.get("h03_rv_extinction", 3.1)),
                        citation=cfg.get("h03_extinction_law_citation", "Cardelli+1989"))
    n_type = int(cfg.get("g3_type_bin_channels", DEFAULT_BIN_CHANNELS))
    n_gof = int(cfg.get("g3_gof_bin_channels", 20))
    inputs = load_fit_inputs(cfg, paths["paths"])
    fs_native = fit_spectrum(cfg, paths["paths"], inputs=inputs, n_channels=n_type)
    wave_range = cfg.get("g3_fit_wave_range_A") or [float(np.min(fs_native.wave_bin)),
                                                   float(np.max(fs_native.wave_bin))]
    out = {}
    for lib in g3._build_libraries(cfg):
        sp = g3._Spectra([lib], lsf=lsf, inputs=inputs, fs_native=fs_native, cfg=cfg, wave_range=wave_range)
        kw = dict(av_axis=av_axis, lsf_fwhm_A=lsf, data_frame=data_frame(cfg), target_fwhm_A=sp.model_target,
                  per_spectrum=True, chi2red_inflate_threshold=float(cfg.get("g3_chi2red_inflate_threshold", 1.5)))
        res = fit_templates(sp.get(n_type), lib, ext,
                            dchi2_confidence=float(cfg.get("g3_dchi2_1sigma_per_param", 1.0)), **kw)
        res_b = fit_templates(sp.get(n_gof), lib, ext, **kw)
        binado = {(r["spt_code"], r.get("object")): r for r in res_b["ranking"]}
        por_subtipo = {}
        for r in res["ranking"]:                    # ya ordenado por χ²: el primero de cada subtipo es el mejor
            por_subtipo.setdefault(r["spt_code"], r)
        filas = []
        for c in sorted(por_subtipo):
            r = por_subtipo[c]
            b = binado.get((r["spt_code"], r.get("object")))
            filas.append(dict(spt=r["spt"], spt_code=float(c), object=r.get("object"), av=float(r["av_best"]),
                              chi2=float(r["chi2"]), dchi2=float(r["chi2"] - res["chi2_min"]),
                              chi2_red_25A=None if b is None else float(b["chi2_red"]),
                              av_25A=None if b is None else float(b["av_best"])))
        nt = producto["library_tests"][lib.name]["native_type"]
        gof = producto["library_tests"][lib.name]["binned_gof"]
        _comprueba(run, lib.name, filas, res, nt, gof)
        out[lib.name] = dict(filas=filas, mejor=res["spt_best"], mejor_objeto=res["spt_best_object"],
                             borde=bool(res["edge"]), av_eje=[float(av_axis[0]), float(av_axis[-1])],
                             umbral=gof.get("threshold"), n_plantillas=int(res["n_templates_fitted"]))
    return out


def _comprueba(run, nombre, filas, res, nt, gof):
    """Lo recalculado es el producto del run: subtipos, Δχ² por subtipo, ganador, su A_V y su χ²_ν binado."""
    guardado = nt["dchi2_by_spt"]
    if sorted(guardado) != sorted(f["spt"] for f in filas):
        raise SystemExit(f"{run}, {nombre}: los subtipos no son los del producto del run")
    escala = max(1.0, max(abs(v) for v in guardado.values()))
    peor = max(abs(f["dchi2"] - guardado[f["spt"]]) for f in filas) / escala
    mejor = next(f for f in filas if f["dchi2"] == 0.0)
    if (peor > TOL_DCHI2 or res["spt_best"] != nt["spt_best"] or abs(res["av_best"] - nt["av_best"]) > 1e-9
            or abs(mejor["chi2_red_25A"] - gof["chi2_red_native_best"]) > 1e-6 * gof["chi2_red_native_best"]):
        raise SystemExit(f"{run}, {nombre}: no reproduce el producto del run (Δχ² difiere en {peor:.2e} relativo; "
                         f"ganador {res['spt_best']} A_V {res['av_best']} contra {nt['spt_best']} {nt['av_best']})")


# ------------------------------------------------------------------ la tabla
def _celdas(f, eje):
    """A_V, Δχ² y χ²_ν (25 Å) de una fila, como se imprimen. El A_V en el extremo superior del eje va con «≥»
    (el ajuste pide al menos ese valor); la fila del mejor subtipo de su biblioteca, en negrita."""
    if f is None:
        return ["--", "--", "--"]
    av = f"{f['av']:.1f}"
    if eje is not None and f["av"] >= eje[1] - 1e-9:
        av = "\\(\\ge\\)" + av
    c = [av, f"{f['dchi2']:.0f}", "--" if f["chi2_red_25A"] is None else f"{f['chi2_red_25A']:.2f}"]
    return [f"\\textbf{{{x}}}" for x in c] if f["dchi2"] == 0.0 else c


def filas_tex(res, desde):
    """Las filas de la tabla, un bloque por biblioteca de `BIBLIOTECAS`: [(nombre, [fila, ...])]. Cada fila: el
    tipo y, por objeto (en el orden de `res`), A_V, Δχ² y χ²_ν en bins de 25 Å de la mejor plantilla de ese tipo.
    Entran los subtipos desde `desde` (código) que tenga la biblioteca en algún objeto."""
    from musepipe.constants import spt_label
    out = []
    for nombre, titulo in BIBLIOTECAS:
        bibs = [r["bibliotecas"].get(nombre) for r in res.values()]
        codigos = sorted({f["spt_code"] for b in bibs if b for f in b["filas"] if f["spt_code"] >= desde})
        filas = []
        for c in codigos:
            celdas = [spt_label(c)]
            for b in bibs:
                f = None if b is None else next((x for x in b["filas"] if x["spt_code"] == c), None)
                celdas += _celdas(f, None if b is None else b["av_eje"])
            filas.append(" & ".join(celdas) + " \\\\")
        if filas:
            out.append((titulo, filas))
    return out


def _numeros(celda):
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", celda)]


def compara_tex(tex, res, desde):
    """Compara `tab:templates_av` (un bloque de filas por biblioteca, separados por `\\hline`) con lo calculado: el
    tipo, las cifras de cada celda, cuáles van en negrita y cuáles con «≥». Devuelve la lista de diferencias."""
    i = tex.find("\\label{tab:templates_av}")
    if i < 0:
        return ["no hay \\label{tab:templates_av} en el tex"]
    partes = tex[i:tex.find("\\end{tabular}", i)].split("\\hline")
    bloques = [[l for l in p.splitlines() if "&" in l] for p in partes[3:-1]] if len(partes) >= 4 else []
    bloques = [b for b in bloques if b]
    esperados = filas_tex(res, desde)
    if len(bloques) != len(esperados):
        return [f"la tabla del tex tiene {len(bloques)} bloques de filas y aquí hay {len(esperados)} bibliotecas"]
    dif = []
    for (titulo, esperadas), datos in zip(esperados, bloques):
        if len(datos) != len(esperadas):
            dif.append(f"{titulo}: {len(datos)} filas en el tex y {len(esperadas)} calculadas")
            continue
        for k, (linea, esp) in enumerate(zip(datos, esperadas)):
            a = [c.strip() for c in linea.rstrip("\\ \n").split("&")]
            b = [c.strip() for c in esp.rstrip("\\ \n").split("&")]
            if len(a) != len(b) or a[0] != b[0]:
                dif.append(f"{titulo}, fila {k + 1}: tex {a[0]!r} con {len(a)} celdas, calculado {b[0]!r} con {len(b)}")
                continue
            for j, (x, y) in enumerate(zip(a[1:], b[1:])):
                if (_numeros(x) != _numeros(y) or ("textbf" in x) != ("textbf" in y)
                        or ("\\ge" in x) != ("\\ge" in y)):
                    dif.append(f"{titulo}, fila {k + 1} ({a[0]}), columna {j + 2}: tex {x!r}, calculado {y!r}")
    return dif


def informe_md(res, desde, dif_tex=None):
    from musepipe.constants import spt_label
    L = ["# La extinción que ajusta cada plantilla, por tipo espectral (ajuste de la Fig. 5)", "",
         "A_V libre en cada plantilla; de cada subtipo, la plantilla de menor χ². Δχ² del ajuste nativo (Fig. 5); "
         "χ²_ν de la misma plantilla en bins de 25 Å (Fig. 6). **Negrita**: el mejor subtipo de la biblioteca.", ""]
    for slug, r in res.items():
        L += [f"## {r['nombre']} (run {r['run']})", ""]
        for nombre, _ in BIBLIOTECAS:
            b = r["bibliotecas"].get(nombre)
            if b is None:
                continue
            L += [f"### {nombre}: mejor {b['mejor']} ({b['mejor_objeto']})" + (", en el borde" if b["borde"] else "")
                  + f"; eje de A_V {b['av_eje'][0]:g}–{b['av_eje'][1]:g} mag; umbral de χ²_ν {b['umbral']:.2f}; "
                  f"{b['n_plantillas']} plantillas", "",
                  "| tipo | plantilla | A_V | Δχ² | χ²_ν (25 Å) | A_V (25 Å) |", "|---|---|---|---|---|---|"]
            for f in b["filas"]:
                n = "**" if f["dchi2"] == 0.0 else ""
                L.append(f"| {n}{f['spt']}{n} | {f['object']} | {n}{f['av']:.1f}{n} | {n}{f['dchi2']:.0f}{n} | "
                         + ("—" if f["chi2_red_25A"] is None else f"{n}{f['chi2_red_25A']:.2f}{n}") + " | "
                         + ("—" if f["av_25A"] is None else f"{f['av_25A']:.1f}") + " |")
            L.append("")
    L += [f"## Filas en LaTeX desde {spt_label(desde)}", "",
          "Un bloque por biblioteca; por fila: tipo y, por objeto (" + ", ".join(r["nombre"] for r in res.values())
          + "), A_V, Δχ² y χ²_ν (25 Å). «≥»: A_V en el extremo superior del eje.", "", "```"]
    for titulo, filas in filas_tex(res, desde):
        L += [f"% {titulo}"] + filas
    L += ["```", ""]
    if dif_tex is not None:
        L.append("- Tabla del tex (`tab:templates_av`): "
                 + ("IGUAL al redondeo impreso" if not dif_tex else "DISTINTA: " + "; ".join(dif_tex)))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", type=Path, default=ROOT,
                    help="raíz que contiene runs/ (por defecto la del repo; necesaria desde un worktree)")
    ap.add_argument("--desde", default="M5", help="primer subtipo de la tabla en LaTeX (por defecto M5)")
    ap.add_argument("--tex", type=Path, help="main.tex del paper: compara la tabla tab:templates_av")
    ap.add_argument("--json", type=Path, help="escribe todo en json")
    ap.add_argument("--md", type=Path, help="escribe el informe en markdown (si no, a la salida estándar)")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    desde = float(spt_code(a.desde))
    res = {}
    for slug, (run, nombre) in runs_del_paper(ROOT).items():
        res[slug] = dict(run=run, nombre=nombre, bibliotecas=ajusta_run(run, a.project_root))
    dif = compara_tex(a.tex.read_text(), res, desde) if a.tex else None
    md = informe_md(res, desde, dif)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md)
        print(f"escrito {a.md}")
    else:
        print(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(dict(objetos=res, desde=a.desde, tex=dif), indent=1, ensure_ascii=False))
        print(f"escrito {a.json}")
    return 1 if dif else 0


if __name__ == "__main__":
    sys.exit(main())
