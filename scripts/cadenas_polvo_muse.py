#!/usr/bin/env python
"""Las cadenas del paper CON EL EXCESO DE POLVO TAMBIÉN EN MUSE: el conjunto que da esa forma (decisión del autor del
2026-11-14, «Sí, en todos»: el término de polvo entra en todos los ajustes).

Con `--polvo-en-muse`, el cuerpo negro de 1500 K del exceso de polvo (Ec. B.1), con la misma r_K, entra también en el
modelo de MUSE; sin él, solo en el IR (`teff_bayes.py`, Ap. D.14 del paper). Como `cadenas_con_peso.py` con el peso:
los scripts de las cifras del paper buscan sus cadenas por etiqueta o por `teff_bayes._de_la_tabla`, y las gemelas
con polvo llevan otra etiqueta (con `polvomuse`) y viven en las carpetas de los lotes. Este script arma una carpeta
con la misma estructura que las de origen en la que cada cadena que puede llevar el término está cambiada por su
gemela con él, con el nombre y la etiqueta de la original. `teff_bayes.forma_polvo` (que `forma_peso` llama) se para
si un script mezcla las dos formas.

Por cada json de cada carpeta de origen (`--origen`, recorrida entera, normalmente un espejo de
`cadenas_con_peso.py` o las carpetas sin peso):
- si el término no le cabe (`teff_bayes.le_cambia_el_polvo`: solo MUSE, solo IR, `evo_solo` o r_K fija en 0), o si
  ya lo lleva, va tal cual (json copiado, npz enlazado);
- si no, su gemela es la cadena de `--gemelas` cuya etiqueta, sin la pieza `polvomuse`, es la etiqueta verdadera de
  la original (la de su json o, si la original ya es una gemela del peso, su `_etiqueta_gemela`), sin el `_nlive<N>`
  viejo en las dos. Tiene que haber una sola, con `polvo_en_muse` y con la misma configuración que la original en todo
  lo demás (las claves de `cadenas_con_peso.CONFIG` y de `teff_bayes.VARIANTES_JSON`, y `banda_una_vez`). La gemela
  entra con el nombre y la etiqueta de la original; guarda su etiqueta en `_etiqueta_polvo`, su json en `_polvo` y la
  original en `_polvo_de` (claves con `_`, que ningún filtro lee). El npz va enlazado;
- si no hay gemela (o hay más de una, o no es la misma configuración), la cadena NO entra (un script que la pida dirá
  que falta, en vez de rellenar el hueco con la de sin polvo) y va a la lista `faltan` del informe.

Las gemelas se buscan solo en las carpetas `--gemelas`, recorridas enteras, sin `comprobaciones/`, `humo/` ni `tmp/`.

Salida: `--salida/<ruta de cada origen relativa a --base>/…` y `--salida/cadenas_polvo_muse.json` (orígenes, gemelas,
cuentas, `faltan` y la procedencia: commit y fecha). Se niega a escribir en una carpeta que ya existe.

uso: python scripts/cadenas_polvo_muse.py --salida DIR --origen DIR [--origen DIR ...] --gemelas DIR [...] [--base DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import cadenas_con_peso as cp  # noqa: E402
from scripts import teff_bayes as tb  # noqa: E402

H = Path.home()
PIEZA = "_polvomuse"


def normaliza(e):
    """Una etiqueta sin el `_nlive<N>` de las etiquetas viejas."""
    return re.sub(r"_nlive\d+", "", e)


def etiqueta_sin_polvo(e):
    """La etiqueta de la original de una gemela: sin la pieza `polvomuse` (y sin el `_nlive<N>` viejo)."""
    return normaliza(e.replace(PIEZA, "", 1))


def etiqueta_verdadera(d):
    """La etiqueta con la que se corrió la cadena: si es una gemela del peso puesta con el nombre de su original
    (`cadenas_con_peso.py`), la suya propia (`_etiqueta_gemela`)."""
    return d.get("_etiqueta_gemela") or d["etiqueta"]


def configuracion(d):
    """La configuración que tienen que compartir una cadena y su gemela con polvo: la de `cadenas_con_peso` (sus
    claves y las de `VARIANTES_JSON`) y el peso por banda; sin `polvo_en_muse`, que es lo que cambia."""
    c = cp.configuracion(d)
    c["banda_una_vez"] = bool(d.get("banda_una_vez"))
    c.pop("polvo_en_muse", None)
    return c


def indice_gemelas(carpetas):
    """{etiqueta sin polvo: [json de la gemela]} de las cadenas con `polvo_en_muse` y su npz."""
    out: dict[str, list[Path]] = {}
    for c in carpetas:
        for f in cp.jsons(c):
            d = cp.lee(f)
            if d is None or not d.get("polvo_en_muse") or not f.with_suffix(".npz").exists():
                continue
            out.setdefault(etiqueta_sin_polvo(d["etiqueta"]), []).append(f)
    return out


def arma(origenes, gemelas, salida, base=H):
    """Escribe el conjunto en `salida`; devuelve el informe (lo que va a `cadenas_polvo_muse.json`)."""
    salida = Path(salida).expanduser()
    if salida.exists():
        raise SystemExit(f"{salida} ya existe: bórrala aparte antes de rehacerla")
    idx = indice_gemelas(gemelas)
    puestas, iguales, faltan = [], [], []
    for o in origenes:
        raiz = Path(o).expanduser()
        if not raiz.is_dir():
            raise SystemExit(f"el origen {o} no existe")
        dest = salida / cp.destino_de(raiz, base)
        for f in cp.jsons(raiz):
            d = cp.lee(f)
            if d is None:
                continue
            out = dest / f.relative_to(raiz)
            out.parent.mkdir(parents=True, exist_ok=True)
            npz = f.with_suffix(".npz")
            if not tb.le_cambia_el_polvo(d) or d.get("polvo_en_muse"):
                out.write_text(f.read_text())
                cp._enlaza(npz, out)
                iguales.append(str(f))
                continue
            cand = idx.get(normaliza(etiqueta_verdadera(d)), [])
            if len(cand) != 1:
                faltan.append(dict(json=str(f), porque=f"{len(cand)} gemelas", gemelas=[str(x) for x in cand]))
                continue
            g = cand[0]
            dg = cp.lee(g)
            ca, cb = configuracion(d), configuracion(dg)
            distintas = sorted(k for k in ca if ca[k] != cb.get(k))
            if distintas:
                faltan.append(dict(json=str(f), gemela=str(g), porque=f"otra configuración en {distintas}"))
                continue
            dg = dict(dg, etiqueta=d["etiqueta"], _etiqueta_polvo=dg["etiqueta"], _polvo=str(g), _polvo_de=str(f))
            out.write_text(json.dumps(dg, indent=1, ensure_ascii=False))
            cp._enlaza(g.with_suffix(".npz"), out)
            puestas.append(dict(original=str(f), gemela=str(g)))
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    informe = dict(que="las cadenas del paper con el exceso de polvo también en MUSE (autor, 2026-11-14)",
                   origenes=[str(Path(o).expanduser()) for o in origenes],
                   gemelas_de=[str(Path(g).expanduser()) for g in gemelas],
                   n_gemelas=len(puestas), n_iguales=len(iguales), n_faltan=len(faltan),
                   puestas=puestas, iguales=iguales, faltan=faltan,
                   procedencia=dict(commit=commit, fecha=dt.datetime.now().isoformat(timespec="seconds")))
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "cadenas_polvo_muse.json").write_text(json.dumps(informe, indent=1, ensure_ascii=False))
    return informe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, required=True, help="la carpeta del conjunto (no debe existir)")
    ap.add_argument("--origen", type=Path, action="append", required=True,
                    help="carpeta de cadenas de una forma del paper (repetible)")
    ap.add_argument("--gemelas", type=Path, action="append", required=True,
                    help="carpeta de un lote con `--polvo-en-muse` (repetible)")
    ap.add_argument("--base", type=Path, default=H,
                    help="cada origen va en --salida con su ruta relativa a esta (por defecto, el home)")
    a = ap.parse_args(argv)
    inf = arma(a.origen, a.gemelas, a.salida, a.base)
    print(f"gemelas puestas {inf['n_gemelas']}; tal cual (sin los dos brazos, evo_solo, r_K = 0 o ya con polvo) "
          f"{inf['n_iguales']}; faltan {inf['n_faltan']}")
    for x in inf["faltan"]:
        print(f"  falta: {x['json']} — {x['porque']}")
    print(f"escrito {a.salida / 'cadenas_polvo_muse.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
