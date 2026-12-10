#!/usr/bin/env python
"""Las cadenas de T_eff con el exceso de polvo también en el espectro MUSE, contra las del paper: la tabla del D.14.

Solo lectura y fuera de la cadena (apéndice D del paper, «The dust excess in the MUSE spectrum», 2026-11-11). Lee
las cadenas de `teff_bayes.py ajusta` (json + npz) y no lanza ninguna. En las cadenas del paper el exceso de polvo
(r_K, T_d) de la Ec. B.1 entra solo en los espectros del infrarrojo; con `teff_bayes.py --polvo-en-muse` entra
también en MUSE (el json lo declara: `polvo_en_muse`).

Cada cadena con el polvo en MUSE se compara con la cadena de referencia de la misma configuración (objeto, rejilla,
modo, A_V, A_V fija, resolución, datos y semilla; `mascaras_muse_compara.clave`) y la misma forma del peso por
banda (`teff_bayes.forma_peso`). Por pareja: el χ²_ν del espectro MUSE con solo el error del dato
(`chi2nu_mejor.MUSE`), las medianas de la escala de MUSE (`s_MUSE`), de r_K, de T_eff, de log g y de A_V
(`posterior`), la mediana del margen Δ sobre el nivel cromosférico (`teff_bayes.margen_de_corrida`, el Δ de la
Tabla B.7) y la diferencia de ln Z (con el polvo en MUSE menos sin él: los datos y el número de parámetros son los
mismos, así que se pueden comparar).

Con `--tex`, compara la tabla del paper (`tab:dust_muse`: un bloque de filas por objeto, separados por `\\hline`;
por fila, «antes → después» de χ²_ν, s_MUSE, T_eff y Δ, y Δ ln Z) con lo calculado, al redondeo impreso; sale con 1
si no coincide. El informe trae las filas en LaTeX.

uso (las cadenas del paper con peso y las del lote del 2026-11-11, en las carpetas de la máquina del autor):

    python scripts/polvo_en_muse_compara.py --project-root RAIZ_CON_RUNS \\
        --cadenas ~/muse_noche_20261102_banda_una_vez/res --cadenas ~/muse_noche_20261104_peso_paper/res \\
        --cadenas ~/muse_noche_20261102_drift_ir/res/drift_peso_s1 \\
        --variantes ~/muse_noche_20261111_lote/cadenas/res \\
        [--tex paper/main.tex] [--json salida.json] [--md salida.md]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import mascaras_muse_compara as mc  # noqa: E402
from scripts import teff_bayes as tb  # noqa: E402

#: el orden de las filas de cada objeto: rejilla y, dentro, A_V (con el prior primero)
REJILLAS = {"btsettl": "BT-Settl", "drift": "DRIFT-PHOENIX", "atmo_ceq1500": "ATMO~2020", "atmo_ceq": "ATMO~2020"}
#: las columnas «antes → después» de la tabla: clave de la pareja, decimales y si llevan signo
COLUMNAS = (("chi2nu_muse", 1, False), ("s_muse", 2, False), ("teff", 0, False), ("margen", 2, True))


def _lado(d, entrada):
    r = mc.resumen_cadena(d, entrada)
    P = d["posterior"]
    return dict(etiqueta=d["etiqueta"], chi2nu_muse=r["chi2nu_muse"], s_muse=P["s_MUSE"]["p50"],
                rk=(P.get("rk") or {}).get("p50"), teff=r["der_teff"], logg=r["der_logg"], av=r["av"],
                margen=r["margen"], logz=d.get("logz"))


def calcula(referencias, variantes, entradas):
    """`referencias`, `variantes`: {etiqueta: json} (de `mascaras_muse_compara.carga`); `entradas`: {slug:
    teff_bayes.entrada_margen}. Devuelve las parejas (cada cadena con `polvo_en_muse` y su referencia), ordenadas por
    objeto, rejilla y A_V, y las etiquetas que no tienen referencia."""
    ref = {}
    for d in referencias.values():
        # desde el 2026-11-14 `polvo_en_muse` no es una variante (es la forma del paper): una referencia es una cadena
        # sin variantes y SIN el polvo en MUSE
        if not tb._es_variante(d) and not d.get("polvo_en_muse"):
            ref.setdefault(mc.clave(d), d)
    parejas, sin_pareja = [], []
    for d in variantes.values():
        if not d.get("polvo_en_muse"):
            continue
        r = ref.get(mc.clave(d))
        if r is None:
            sin_pareja.append(d["etiqueta"])
            continue
        tb.forma_peso([r, d], "una cadena con el polvo en MUSE y su referencia", mezcla_polvo=True)
        a, b = _lado(r, entradas[d["slug"]]), _lado(d, entradas[d["slug"]])
        parejas.append(dict(slug=d["slug"], rejilla=d.get("rejilla", "btsettl"), av_fija=d.get("av_fija"), sin=a, con=b,
                            dlnz=None if a["logz"] is None or b["logz"] is None else b["logz"] - a["logz"]))
    orden = list(REJILLAS)
    parejas.sort(key=lambda p: (p["slug"], orden.index(p["rejilla"]) if p["rejilla"] in orden else len(orden),
                                -1.0 if p["av_fija"] is None else float(p["av_fija"])))
    return dict(parejas=parejas, sin_pareja=sorted(sin_pareja))


def _num(x, nd, signo=False):
    t = f"{x:+.{nd}f}" if signo else f"{x:.{nd}f}"
    return f"{0.0:.{nd}f}" if float(t) == 0 else t      # el cero, sin signo


def fila_tex(p):
    """La fila de una pareja: «Rejilla, A_V», y por columna de `COLUMNAS` «antes → después»; Δ ln Z va tercera."""
    nombre = REJILLAS.get(p["rejilla"], p["rejilla"])
    av = "prior on \\(A_V\\)" if p["av_fija"] is None else f"\\(A_V = {float(p['av_fija']):.1f}\\)"
    celdas = [f"\\quad {nombre}, {av}"]
    for clave, nd, signo in COLUMNAS:
        celdas.append(f"\\({_num(p['sin'][clave], nd, signo)} \\rightarrow {_num(p['con'][clave], nd, signo)}\\)")
    celdas.insert(3, "--" if p["dlnz"] is None else f"\\({_num(p['dlnz'], 1, True)}\\)")
    return " & ".join(celdas) + " \\\\"


def filas_tex(res, slugs=None):
    """[(slug, [fila, ...])] en el orden de `slugs` (por defecto, el de las parejas)."""
    slugs = slugs or list(dict.fromkeys(p["slug"] for p in res["parejas"]))
    return [(s, [fila_tex(p) for p in res["parejas"] if p["slug"] == s]) for s in slugs]


def _numeros(celda):
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", celda.replace("A_V", ""))]


def compara_tex(tex, res, slugs=None):
    """Compara `tab:dust_muse` (un bloque de filas por objeto, separados por `\\hline`) con lo calculado: el nombre de
    cada fila y las cifras de cada celda. Devuelve la lista de diferencias."""
    i = tex.find("\\label{tab:dust_muse}")
    if i < 0:
        return ["no hay \\label{tab:dust_muse} en el tex"]
    partes = tex[i:tex.find("\\end{tabular}", i)].split("\\hline")
    bloques = [[l for l in p.splitlines() if "&" in l] for p in partes[3:-1]] if len(partes) >= 4 else []
    bloques = [b for b in bloques if b]
    esperados = filas_tex(res, slugs)
    if len(bloques) != len(esperados):
        return [f"la tabla del tex tiene {len(bloques)} bloques de filas y aquí hay {len(esperados)} objetos"]
    dif = []
    for (slug, esperadas), datos in zip(esperados, bloques):
        if len(datos) != len(esperadas):
            dif.append(f"{slug}: {len(datos)} filas en el tex y {len(esperadas)} calculadas")
            continue
        for k, (linea, esp) in enumerate(zip(datos, esperadas)):
            a = [c.strip() for c in linea.rstrip("\\ \n").split("&")]
            b = [c.strip() for c in esp.rstrip("\\ \n").split("&")]
            if len(a) != len(b):
                dif.append(f"{slug}, fila {k + 1}: {len(a)} celdas en el tex y {len(b)} calculadas")
                continue
            for j, (x, y) in enumerate(zip(a, b)):
                if (x != y) if j == 0 else (_numeros(x) != _numeros(y)):
                    dif.append(f"{slug}, fila {k + 1}, columna {j + 1}: tex {x!r}, calculado {y!r}")
    return dif


def informe_md(res, dif_tex=None):
    L = ["# El exceso de polvo también en el espectro MUSE: cada cadena contra su referencia", "",
         "| objeto | rejilla | A_V | χ²_ν MUSE | s_MUSE | Δ ln Z | T_eff (K) | log g | A_V post | r_K | Δ (dex) |",
         "|---" * 11 + "|"]
    for p in res["parejas"]:
        a, b = p["sin"], p["con"]
        def par(k, f):
            return "—" if a[k] is None or b[k] is None else f"{format(a[k], f)} → {format(b[k], f)}"
        L.append(f"| {p['slug']} | {p['rejilla']} | {'prior' if p['av_fija'] is None else p['av_fija']} | "
                 f"{par('chi2nu_muse', '.1f')} | {par('s_muse', '.2f')} | "
                 f"{'—' if p['dlnz'] is None else format(p['dlnz'], '+.1f')} | {par('teff', '.0f')} | {par('logg', '.2f')} | "
                 f"{par('av', '.2f')} | {par('rk', '.2f')} | {par('margen', '+.2f')} |")
    L += ["", "Las filas en LaTeX, un bloque por objeto:", "", "```"]
    for s, filas in filas_tex(res):
        L += [f"% {s}"] + filas
    L += ["```", ""]
    if res["sin_pareja"]:
        L.append(f"- Sin cadena de referencia: {', '.join(res['sin_pareja'])}")
    if dif_tex is not None:
        L.append("- Tabla del tex (`tab:dust_muse`): "
                 + ("IGUAL al redondeo impreso" if not dif_tex else "DISTINTA: " + "; ".join(dif_tex)))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cadenas", type=Path, action="append", required=True,
                    help="directorio de las cadenas de referencia (repetible, se recorre entero)")
    ap.add_argument("--variantes", type=Path, action="append", required=True,
                    help="directorio de las cadenas con --polvo-en-muse (repetible, se recorre entero)")
    ap.add_argument("--project-root", type=Path, default=ROOT,
                    help="raíz que contiene runs/ (por defecto la del repo; necesaria desde un worktree)")
    ap.add_argument("--tex", type=Path, help="main.tex del paper: compara la tabla tab:dust_muse")
    ap.add_argument("--json", type=Path, help="escribe todo en json")
    ap.add_argument("--md", type=Path, help="escribe el informe en markdown (si no, a la salida estándar)")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    raiz = tb.fija_raiz(a.project_root)
    referencias, variantes = mc.carga(a.cadenas), mc.carga(a.variantes)
    slugs = sorted({d["slug"] for d in variantes.values() if d.get("polvo_en_muse")})
    res = calcula(referencias, variantes, {s: tb.entrada_margen(s, root=raiz) for s in slugs})
    dif = compara_tex(a.tex.read_text(), res) if a.tex else None
    md = informe_md(res, dif)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md)
        print(f"escrito {a.md}")
    else:
        print(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(dict(res, tex=dif), indent=1, default=float, ensure_ascii=False))
        print(f"escrito {a.json}")
    return 1 if dif else 0


if __name__ == "__main__":
    sys.exit(main())
