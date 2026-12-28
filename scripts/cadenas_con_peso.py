#!/usr/bin/env python
"""Las cadenas del paper CON EL PESO POR BANDA: el conjunto que da la forma de referencia (decisión 5 del autor,
2026-11-05: «adoptar B, pero el paper y el reporte deben tanto mencionar el peso como indicar cómo sería si no se
aplicara el peso»).

Con `--banda-una-vez`, cada espectro del IR pesa 1/N en la verosimilitud (N = espectros de su banda); sin él, las
bandas con dos espectros pesan el doble (`teff_bayes.py`, D.12 del paper). Los scripts de las cifras del paper buscan
sus cadenas por etiqueta o por `teff_bayes._de_la_tabla`, y las gemelas con peso llevan otra etiqueta (con
`bandaunavez`) y viven en las carpetas de los lotes. Este script arma una carpeta con la misma estructura que las del
paper en la que cada cadena que ve el IR está cambiada por su gemela con peso, con el nombre y la etiqueta de la
original. Así cada script del paper da la forma con peso con las carpetas de aquí, y la forma sin peso con las de
siempre, sin cambiar cómo busca. `teff_bayes.forma_peso` se para si un script mezcla las dos.

Por cada json de cada carpeta de origen (`--origen`, recorrida entera):
- si el peso no la cambia (`teff_bayes.le_cambia_el_peso`: solo MUSE o `evo_solo`), o si ya lleva el peso, va tal
  cual (json copiado, npz enlazado);
- si no, su gemela es la cadena de `--gemelas` cuya etiqueta, sin la pieza `bandaunavez`, es la de la original (sin
  la pieza `_nlive<N>` de las etiquetas viejas). Tiene que haber una sola, con `banda_una_vez` y con la misma
  configuración que la original en todas las claves que la definen (`CONFIG` y las de
  `teff_bayes.VARIANTES_JSON`). La gemela entra con el nombre y la etiqueta de la original; guarda su etiqueta en
  `_etiqueta_gemela`, su json en `_gemela` y la original en `_gemela_de` (claves con `_`, que ningún filtro lee). El
  npz va enlazado;
- si no hay gemela (o hay más de una, o no es la misma configuración), la cadena NO entra (un script que la pida dirá
  que falta, en vez de rellenar el hueco con la de sin peso) y va a la lista `faltan` del informe.

Las gemelas se buscan solo en las carpetas `--gemelas`, recorridas enteras, sin `comprobaciones/`, `humo/` ni `tmp/`
(el humo de los lotes tiene las mismas etiquetas con 30 puntos vivos).

Salida: `--salida/<ruta de cada origen relativa a --base>/…` y `--salida/cadenas_con_peso.json` (orígenes, gemelas,
cuentas, `faltan` y la procedencia: commit y fecha). Se niega a escribir en una carpeta que ya existe.

Las carpetas por defecto son las de las cifras del paper (las de los docstrings de `teff_cifras_texto.py`,
`delta_entre_rejillas.py`, `d5_intervalos_muse.py`, `disco_pruebas_ajuste.py`, `halpha_criterios.py`,
`disco_cotas.py`, `paper_figures.py` y `paper_cifras_atmo.py`, más las plantillas del D.11 con T_d libre hasta
3000 K) y las de los lotes con peso del 2026-11-02 al 11-05. Sin esas plantillas (2026-11-05), entran 468 gemelas (las
mismas que el espejo de sesión del 11-04), 58 cadenas van tal cual y faltan las 8 de
`~/muse_sesion_20261014/teff_mcmc/res` (s0), que ningún script del paper usa; con ellas, 24 gemelas más.

uso: python scripts/cadenas_con_peso.py --salida DIR [--origen DIR ...] [--gemelas DIR ...] [--base DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teff_bayes as tb  # noqa: E402

H = Path.home()
#: las carpetas de cadenas que leen los scripts de las cifras del paper (máquina del autor, 2026-11-05)
ORIGENES = ("~/muse_noche_20261024_c4/cadenas", "~/muse_sesion_20261018/teff_datos_logg5/res",
            "~/muse_sesion_20261016/teff_datos/res_drift", "~/muse_noche_20261021/res",
            "~/muse_sesion_20261014/teff_mcmc/res", "~/muse_noche_20261029_disco/lote/res",
            "~/muse_noche_20261030/lote/res", "~/muse_noche_20261030/lote_pl3000/res",
            "~/muse_sesion_20261026/claudio/atmo/res", "~/muse_noche_20261027/atmo_s2/res")
#: las carpetas de los lotes con `--banda-una-vez` (2026-11-02 a 11-05; el del 11-05, las 24 plantillas del D.11 con
#: T_d libre hasta 3000 K, que faltaban)
GEMELAS = ("~/muse_noche_20261102_banda_una_vez/res", "~/muse_noche_20261102_drift_ir/res",
           "~/muse_noche_20261103_rejillas_b7/res", "~/muse_noche_20261104_peso_paper/res",
           "~/muse_noche_20261104_peso_paper/extra/res", "~/muse_noche_20261104_peso_paper/atmo/res",
           "~/muse_noche_20261105_pl3000_peso/res")
#: carpetas de los lotes que no son cadenas de verdad
FUERA = ("comprobaciones", "humo", "tmp")
#: las claves que definen la configuración de una cadena, con su valor si faltan (además de las de
#: `teff_bayes.VARIANTES_JSON`). `degrada` falta en las cadenas viejas y en las rejillas sin degradado: cuadratura.
CONFIG = {"slug": None, "run": None, "modo": None, "av": None, "av_fija": None, "rejilla": "btsettl",
          "datos": "todo", "r_analisis": 500, "degrada": "cuadratura", "tracks": None, "nlive": None,
          "semilla": None, "verdad": None,
          # desde el 2026-11-14 `polvo_en_muse` no está en `VARIANTES_JSON`: la gemela con peso tiene que tener el
          # mismo que la original
          "polvo_en_muse": False}
PIEZA = "_bandaunavez"


def configuracion(d):
    """La configuración de una cadena: las claves de `CONFIG` y de `teff_bayes.VARIANTES_JSON`, con sus valores por
    defecto (sin `banda_una_vez`, que es lo que cambia entre una cadena y su gemela)."""
    c = {k: (d.get(k) if d.get(k) is not None else v) for k, v in CONFIG.items()}
    c.update({k: d.get(k, v) for k, v in tb.VARIANTES_JSON.items()})
    return c


def etiqueta_sin_peso(e):
    """La etiqueta de la original de una gemela: sin la pieza `bandaunavez` (y sin el `_nlive<N>` viejo)."""
    return re.sub(r"_nlive\d+", "", e.replace(PIEZA, "", 1))


def jsons(raiz):
    """Los json de `raiz`, recorrida entera (siguiendo enlaces), sin las carpetas de `FUERA`, en orden."""
    out = []
    # sin `sorted(os.walk(...))`: consumiría el recorrido antes de podar `dirs`, y las carpetas de `FUERA` entrarían
    for r, dirs, ficheros in os.walk(Path(raiz).expanduser(), followlinks=True):
        dirs[:] = sorted(x for x in dirs if x not in FUERA)
        out += [Path(r) / f for f in sorted(ficheros) if f.endswith(".json")]
    return out


def lee(f):
    try:
        d = json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and "etiqueta" in d and "slug" in d else None


def indice_gemelas(carpetas):
    """{etiqueta sin peso: [json de la gemela]} de las cadenas con `banda_una_vez` y su npz."""
    out: dict[str, list[Path]] = {}
    for c in carpetas:
        for f in jsons(c):
            d = lee(f)
            if d is None or not d.get("banda_una_vez") or not f.with_suffix(".npz").exists():
                continue
            out.setdefault(etiqueta_sin_peso(d["etiqueta"]), []).append(f)
    return out


def destino_de(origen, base):
    o = Path(origen).expanduser().resolve()
    try:
        return o.relative_to(Path(base).expanduser().resolve())
    except ValueError:
        return Path(o.name)


def _enlaza(npz, destino):
    if npz.exists():
        destino.with_suffix(".npz").symlink_to(npz.resolve())


def arma(origenes, gemelas, salida, base=H):
    """Escribe el conjunto en `salida`; devuelve el informe (lo que va a `cadenas_con_peso.json`)."""
    salida = Path(salida).expanduser()
    if salida.exists():
        raise SystemExit(f"{salida} ya existe: bórrala aparte antes de rehacerla")
    idx = indice_gemelas(gemelas)
    puestas, iguales, faltan = [], [], []
    for o in origenes:
        raiz = Path(o).expanduser()
        if not raiz.is_dir():
            raise SystemExit(f"el origen {o} no existe")
        dest = salida / destino_de(raiz, base)
        for f in jsons(raiz):
            d = lee(f)
            if d is None:
                continue
            out = dest / f.relative_to(raiz)
            out.parent.mkdir(parents=True, exist_ok=True)
            npz = f.with_suffix(".npz")
            if not tb.le_cambia_el_peso(d) or d.get("banda_una_vez"):
                out.write_text(f.read_text())
                _enlaza(npz, out)
                iguales.append(str(f))
                continue
            cand = idx.get(etiqueta_sin_peso(d["etiqueta"]), [])
            if len(cand) != 1:
                faltan.append(dict(json=str(f), porque=f"{len(cand)} gemelas", gemelas=[str(x) for x in cand]))
                continue
            g = cand[0]
            dg = lee(g)
            distintas = sorted(k for k, v in configuracion(d).items() if configuracion(dg)[k] != v)
            if distintas:
                faltan.append(dict(json=str(f), gemela=str(g), porque=f"otra configuración en {distintas}"))
                continue
            dg = dict(dg, etiqueta=d["etiqueta"], _etiqueta_gemela=dg["etiqueta"], _gemela=str(g), _gemela_de=str(f))
            out.write_text(json.dumps(dg, indent=1, ensure_ascii=False))
            _enlaza(g.with_suffix(".npz"), out)
            puestas.append(dict(original=str(f), gemela=str(g)))
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    informe = dict(que="las cadenas del paper con el peso por banda (decisión 5, 2026-11-05)",
                   origenes=[str(Path(o).expanduser()) for o in origenes],
                   gemelas_de=[str(Path(g).expanduser()) for g in gemelas],
                   n_gemelas=len(puestas), n_iguales=len(iguales), n_faltan=len(faltan),
                   puestas=puestas, iguales=iguales, faltan=faltan,
                   procedencia=dict(commit=commit, fecha=dt.datetime.now().isoformat(timespec="seconds")))
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "cadenas_con_peso.json").write_text(json.dumps(informe, indent=1, ensure_ascii=False))
    return informe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, required=True, help="la carpeta del conjunto (no debe existir)")
    ap.add_argument("--origen", type=Path, action="append",
                    help="carpeta de cadenas del paper (repetible; por defecto `ORIGENES`)")
    ap.add_argument("--gemelas", type=Path, action="append",
                    help="carpeta de un lote con `--banda-una-vez` (repetible; por defecto `GEMELAS`)")
    ap.add_argument("--base", type=Path, default=H,
                    help="cada origen va en --salida con su ruta relativa a esta (por defecto, el home)")
    a = ap.parse_args(argv)
    inf = arma(a.origen or ORIGENES, a.gemelas or GEMELAS, a.salida, a.base)
    print(f"gemelas puestas {inf['n_gemelas']}; tal cual (sin IR, evo_solo o ya con peso) {inf['n_iguales']}; "
          f"faltan {inf['n_faltan']}")
    for x in inf["faltan"]:
        print(f"  falta: {x['json']} — {x['porque']}")
    print(f"escrito {a.salida / 'cadenas_con_peso.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
