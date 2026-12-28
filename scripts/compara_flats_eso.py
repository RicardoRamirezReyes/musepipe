#!/usr/bin/env python3
"""Nuestro MASTER_FLAT de A1 contra el MASTER_FLAT que ESO hizo con los MISMOS flats crudos.

Comprobación independiente de la reducción A1, fuera de la cadena; no cambia ningún producto. Las descargas del
archivo de ESO traen, además de los crudos, calibraciones que ESO procesó (`M.MUSE.*`). Si uno de sus MASTER_FLAT
sale de exactamente los FLAT crudos que usa nuestra reducción en una noche, los dos son procesados independientes de
la misma entrada y se pueden comparar píxel a píxel.

El script no sabe nada de ningún objeto. Se le dan la carpeta con las calibraciones de ESO (`--eso-dir`) y las
noches de nuestra reducción por noche (`--noche DIR[=ETIQUETA]`, la carpeta que contiene `sof/flat.sof` y
`products/flat/`). Para cada noche busca él mismo, en las cabeceras, el MASTER_FLAT y la TRACE_TABLE de ESO con
los mismos crudos, y para si no hay uno exacto. `--entrada-distinta DIR[=ETIQUETA]` compara en cambio con el
MASTER_FLAT de ESO que comparte más crudos: mide cuánto se aparta un flat con otra entrada y no valida nada.

Lo que difiere entre los dos procesados se lee de las cabeceras y queda en `resultados.json`: la versión del
pipeline, los parámetros (`edgefrac`…), las calibraciones (ESO pasa una BADPIX_TABLE al flat) y si nuestro
MASTER_BIAS sale de los mismos BIAS crudos que el de ESO (`bias.mismos_crudos`).

Da, por comparación y por IFU: la razón nuestro/ESO en los píxeles iluminados y válidos en los dos (mediana, σ
robusta, percentiles, fracción con |r/med − 1| > 0.5 %, 1 %, 5 %), separada en interior de slice y borde (≤ 3 px), el
desacuerdo de DQ, la diferencia de las trazas (centro, bordes, ancho), el perfil de la razón por fila del CCD
(máximo de |mediana por fila − 1| en tres tramos) y el nivel de nuestro flat por fila. Escribe `resultados.json`,
`perfiles.npz` y figuras en `--out`.

Resultado del 2026-12-02 (`~/muse_sesion_20261202/flats_eso/`, Q22 del documento de preguntas):
  * ROXs 12 b, noches 08-29 y 08-31: σ robusta de la razón 4–6e-5, ningún píxel pasa del 0.5 %;
  * ROXs 42B b, noche 08-30: idéntico bit a bit (nuestro bias sale de los mismos BIAS crudos que el de ESO), así
    que toda la diferencia de 12 b viene del master bias;
  * ROXs 42B b, noche 08-28 (flat de solo lámpara): 23 IFU como 12 b; en la IFU 4 el flat de ESO combinó 10 de los
    11 crudos (7.1e-4, lo esperado entre 10 y 11 cuadros);
  * ROXs 42B b, flat viejo del 08-28 (lámpara + crepúsculo, entrada distinta): σ 10–11 %, hasta ×2.3.
Los comandos de ese día (las calibraciones de ESO de las dos descargas son los mismos ficheros; las de 12 b se
borraron de ~/Descargas, así que las dos comparaciones leen las de 42B b):

  python scripts/compara_flats_eso.py --titulo "ROXs 12 b" --eso-dir /mnt/2TB/MUSE_Data/ROXs_42B_b \\
      --noche "/mnt/2TB/MUSE_work/ROXs12b_multinight_raw_20260728_by_night/night_2022-08-29=night 2022-08-29" \\
      --noche "/mnt/2TB/MUSE_work/ROXs12b_multinight_raw_20260728_by_night/night_2022-08-31=night 2022-08-31" \\
      --out ~/muse_sesion_20261202/flats_eso/12b_desde_2TB
  python scripts/compara_flats_eso.py --titulo "ROXs 42B b" --eso-dir /mnt/2TB/MUSE_Data/ROXs_42B_b \\
      --noche "/mnt/2TB/MUSE_work/ROXs42Bb_raw_reduction_by_night_lampflat/night_2022-08-28=night 2022-08-28, lamp-only flat (November)" \\
      --noche "/mnt/2TB/MUSE_work/ROXs42Bb_raw_reduction_by_night/night_2022-08-30=night 2022-08-30" \\
      --entrada-distinta "/mnt/2TB/MUSE_work/ROXs42Bb_raw_reduction_by_night/night_2022-08-28=night 2022-08-28, old flat (lamp + twilight, July)" \\
      --out ~/muse_sesion_20261202/flats_eso/42Bb

uso: python scripts/compara_flats_eso.py --eso-dir DIR --noche DIR[=ETIQUETA] [...] [--entrada-distinta DIR[=ETIQUETA]] --out DIR
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

N_IFU = 24
UMBRAL_ILUMINADO = 0.2   # flat normalizado: ~1 dentro de los slices, ~0 entre ellos
BORDE_PX = 3             # píxeles a cada lado del borde que cuentan como "borde"
BLOQUE = 32              # lado del bloque para el mapa de la razón
TRAMOS_FILAS = ((0, 250), (250, 500), (500, 4112))


def _crudos(header: fits.Header) -> set[str]:
    # astropy expone las claves HIERARCH SIN el prefijo al recorrer la cabecera: el prefijo es opcional.
    return {header[k] for k in header if re.fullmatch(r"(HIERARCH )?ESO PRO REC1 RAW\d+ NAME", k)}


def _cal(header: fits.Header) -> dict[str, str]:
    out = {}
    for k in header:
        m = re.fullmatch(r"(HIERARCH )?ESO PRO REC1 CAL(\d+) CATG", k)
        if m:
            out[header[k]] = header.get(f"HIERARCH ESO PRO REC1 CAL{m.group(2)} NAME", "?")
    return out


def _params(header: fits.Header) -> dict[str, str]:
    p: dict[str, dict[str, str]] = {}
    for k in header:
        m = re.fullmatch(r"(?:HIERARCH )?ESO PRO REC1 PARAM(\d+) (NAME|VALUE)", k)
        if m:
            p.setdefault(m.group(1), {})[m.group(2)] = header[k]
    return {v.get("NAME"): v.get("VALUE") for v in p.values()}


def _sof(nuestro: Path, etiqueta: str) -> dict[str, Path]:
    """nombre -> ruta de cada línea con la etiqueta `etiqueta` del flat.sof de esa noche."""
    out = {}
    for linea in (nuestro / "sof" / "flat.sof").read_text().splitlines():
        p = linea.split()
        if len(p) == 2 and p[1] == etiqueta:
            out[Path(p[0]).name] = Path(p[0])
    return out


def _catalogo_eso(eso_dir: Path) -> list[dict]:
    """Los MASTER_FLAT y TRACE_TABLE procesados por ESO en `eso_dir`, con los crudos de los que salen."""
    out = []
    for f in sorted(eso_dir.glob("M.MUSE.*.fits")):
        h = fits.getheader(f, 0)
        catg = h.get("HIERARCH ESO PRO CATG")
        if catg in ("MASTER_FLAT", "TRACE_TABLE"):
            out.append({"fichero": f.name, "catg": catg, "crudos": _crudos(h)})
    return out


def _busca(catalogo: list[dict], catg: str, crudos: set[str], exacta: bool = True) -> dict:
    """El fichero de ESO de categoría `catg` con los mismos crudos (`exacta`) o con más crudos en común."""
    candidatos = [c for c in catalogo if c["catg"] == catg]
    if exacta:
        iguales = [c for c in candidatos if c["crudos"] == crudos]
        if len(iguales) != 1:
            raise SystemExit(f"{len(iguales)} {catg} de ESO con exactamente estos {len(crudos)} crudos (hace falta 1)")
        return iguales[0]
    comun = [len(c["crudos"] & crudos) for c in candidatos]
    mejor = max(comun, default=0)
    if mejor == 0 or comun.count(mejor) != 1:
        raise SystemExit(f"no hay un único {catg} de ESO con más crudos en común ({mejor} en común)")
    return candidatos[comun.index(mejor)]


def _noche(arg: str) -> tuple[Path, str]:
    """`DIR[=ETIQUETA]` -> (carpeta de la noche, etiqueta para tablas y figuras)."""
    ruta, _, etiqueta = arg.partition("=")
    ruta = Path(ruta).expanduser()
    return ruta, etiqueta or ruta.name


def plan(eso_dir: Path, noches: list[str], distintas: list[str]) -> list[dict]:
    """Una comparación por noche, con los ficheros de ESO elegidos por sus crudos."""
    catalogo = _catalogo_eso(eso_dir)
    out = []
    for k, (arg, misma) in enumerate([(a, True) for a in noches] + [(a, False) for a in distintas], 1):
        nuestro, etiqueta = _noche(arg)
        crudos = set(_sof(nuestro, "FLAT"))
        flat = _busca(catalogo, "MASTER_FLAT", crudos, exacta=misma)
        traza = _busca(catalogo, "TRACE_TABLE", flat["crudos"], exacta=True)
        out.append(dict(clave=f"{k:02d}_{nuestro.name.removeprefix('night_')}", etiqueta=etiqueta, nuestro=nuestro,
                        eso_flat=flat["fichero"], eso_traza=traza["fichero"], misma_entrada=misma))
    return out


def _estadisticas(r: np.ndarray) -> dict[str, float]:
    if r.size == 0:
        return {"n": 0}
    med = float(np.median(r))
    rel = r / med - 1.0
    mad = float(np.median(np.abs(rel - np.median(rel))))
    p = np.percentile(r, [0.1, 1, 99, 99.9])
    return {
        "n": int(r.size),
        "mediana": med,
        "sigma_robusta_rel": 1.4826 * mad,
        "p0.1": float(p[0]), "p1": float(p[1]), "p99": float(p[2]), "p99.9": float(p[3]),
        "frac_gt_0.5pc": float(np.mean(np.abs(rel) > 0.005)),
        "frac_gt_1pc": float(np.mean(np.abs(rel) > 0.01)),
        "frac_gt_5pc": float(np.mean(np.abs(rel) > 0.05)),
    }


def _traza(tabla, y: np.ndarray) -> dict[str, np.ndarray]:
    """x(y) del centro (tc0), borde izquierdo (tc1) y derecho (tc2) de cada slice: polinomio en la fila."""
    out = {}
    for j, nombre in enumerate(("centro", "izq", "der")):
        cols = sorted(c for c in tabla.columns.names if c.startswith(f"tc{j}_"))
        coef = np.array([tabla[c] for c in cols], dtype=float)          # (grado+1, n_slices)
        out[nombre] = np.array([np.polynomial.polynomial.polyval(y, coef[:, s]) for s in range(coef.shape[1])])
    out["ancho"] = out["der"] - out["izq"]
    return out


def compara(eso_dir: Path, c: dict) -> tuple[dict, dict]:
    dir_flat = c["nuestro"] / "products" / "flat"
    res: dict = {"clave": c["clave"], "etiqueta": c["etiqueta"], "nuestro_dir": str(c["nuestro"]),
                 "eso_flat": c["eso_flat"], "eso_traza": c["eso_traza"], "misma_entrada": c["misma_entrada"],
                 "ifus": {}}
    perf: dict = {"filas_mediana": [], "mapas": [], "nivel_nuestro_por_fila": []}

    with fits.open(eso_dir / c["eso_flat"], memmap=True) as he, \
            fits.open(eso_dir / c["eso_traza"], memmap=True) as hte:
        h0e = he[0].header
        crudos_eso, nuestros = _crudos(h0e), _sof(c["nuestro"], "FLAT")
        solo_eso, solo_nuestro = crudos_eso - set(nuestros), set(nuestros) - crudos_eso
        res["crudos"] = {"eso": len(crudos_eso), "nuestro": len(nuestros), "comunes": len(crudos_eso & set(nuestros)),
                         "solo_eso": sorted(solo_eso), "solo_nuestro": sorted(solo_nuestro)}
        if solo_nuestro:
            tipos: dict[str, int] = {}
            for x in sorted(solo_nuestro):
                t = fits.getheader(nuestros[x], 0).get("HIERARCH ESO DPR TYPE")
                tipos[t] = tipos.get(t, 0) + 1
            res["crudos"]["tipos_solo_nuestro"] = tipos
        if c["misma_entrada"] and (solo_eso or solo_nuestro):
            raise SystemExit(f"{c['clave']}: los crudos de ESO y los nuestros NO son los mismos "
                             f"(solo ESO {sorted(solo_eso)}, solo nuestros {sorted(solo_nuestro)})")
        if c["misma_entrada"] and _crudos(hte[0].header) != crudos_eso:
            raise SystemExit(f"{c['clave']}: la TRACE_TABLE de ESO no sale de los mismos crudos que su flat")
        with fits.open(dir_flat / "MASTER_FLAT-01.fits", memmap=True) as h1:
            h0n = h1[0].header
        res["eso"] = {"pipe": h0e.get("HIERARCH ESO PRO REC1 PIPE ID"), "cal": _cal(h0e), "params": _params(h0e)}
        res["nuestro"] = {"pipe": h0n.get("HIERARCH ESO PRO REC1 PIPE ID"), "cal": _cal(h0n), "params": _params(h0n)}
        # ¿El bias de los dos sale de los mismos BIAS crudos? ESO nombra su bias por el primer crudo (r.MUSE.<crudo>_tpl).
        bias_nuestro = _sof(c["nuestro"], "MASTER_BIAS")
        crudos_bias = sorted(_crudos(fits.getheader(next(iter(bias_nuestro.values())), 0))) if bias_nuestro else []
        nombre_bias_eso = res["eso"]["cal"].get("MASTER_BIAS", "")
        res["bias"] = {"eso": nombre_bias_eso, "nuestro": sorted(bias_nuestro),
                       "nuestro_crudos": [crudos_bias[0], crudos_bias[-1]] if crudos_bias else [],
                       "mismos_crudos": bool(crudos_bias) and crudos_bias[0].removesuffix(".fits") in nombre_bias_eso}

        y = np.arange(1, 4113, 16, dtype=float)
        for ifu in range(1, N_IFU + 1):
            de = he[f"CHAN{ifu:02d}.DATA"].data.astype(np.float64)
            qe = he[f"CHAN{ifu:02d}.DQ"].data
            with fits.open(dir_flat / f"MASTER_FLAT-{ifu:02d}.fits", memmap=True) as hn:
                dn = hn["DATA"].data.astype(np.float64)
                qn = hn["DQ"].data.copy()
            if de.shape != dn.shape:
                raise SystemExit(f"{c['clave']} IFU {ifu}: formas distintas {de.shape} contra {dn.shape}")

            ilum = (de > UMBRAL_ILUMINADO) & (dn > UMBRAL_ILUMINADO) & np.isfinite(de) & np.isfinite(dn)
            valido = ilum & (qe == 0) & (qn == 0)
            interior = ndimage.binary_erosion(ilum, structure=np.ones((1, 2 * BORDE_PX + 1), bool))
            r = np.full(de.shape, np.nan)
            r[valido] = dn[valido] / de[valido]

            malo_e, malo_n = qe != 0, qn != 0
            d = {
                "todo": _estadisticas(r[valido]),
                "interior": _estadisticas(r[valido & interior]),
                "borde": _estadisticas(r[valido & ~interior]),
                "dq": {
                    "eso": int(malo_e.sum()), "nuestro": int(malo_n.sum()),
                    "ambos": int((malo_e & malo_n).sum()),
                    "solo_eso": int((malo_e & ~malo_n).sum()), "solo_nuestro": int((malo_n & ~malo_e).sum()),
                    "solo_eso_iluminado": int((malo_e & ~malo_n & ilum).sum()),
                    "solo_nuestro_iluminado": int((malo_n & ~malo_e & ilum).sum()),
                },
                "frac_iluminada": float(ilum.mean()),
            }
            with fits.open(dir_flat / f"TRACE_TABLE-{ifu:02d}.fits", memmap=True) as ht:
                xe, xn = _traza(hte[f"CHAN{ifu:02d}"].data, y), _traza(ht[1].data, y)
                n_sl = [int(len(hte[f"CHAN{ifu:02d}"].data)), int(len(ht[1].data))]
            dif = {k: xn[k] - xe[k] for k in ("centro", "izq", "der", "ancho")}
            d["traza"] = {
                "n_slices": n_sl,
                **{f"d{k}_mediana_px": float(np.median(v)) for k, v in dif.items()},
                **{f"d{k}_max_abs_px": float(np.max(np.abs(v))) for k, v in dif.items()},
            }

            med = np.nanmedian(r)
            ny, nx = r.shape[0] // BLOQUE, r.shape[1] // BLOQUE
            bloques = r[: ny * BLOQUE, : nx * BLOQUE].reshape(ny, BLOQUE, nx, BLOQUE)
            with warnings.catch_warnings():   # filas o bloques sin píxeles iluminados: NaN a propósito
                warnings.simplefilter("ignore", RuntimeWarning)
                fila = np.nanmedian(r, axis=1) / med
                perf["filas_mediana"].append(fila)
                perf["mapas"].append(np.nanmedian(bloques, axis=(1, 3)) / med)
                nivel = np.where(valido, dn, np.nan)
                perf["nivel_nuestro_por_fila"].append(np.nanmedian(nivel, axis=1))
            d["perfil_filas_max_abs_pc"] = {
                f"{a}-{b}": (float(np.nanmax(np.abs(fila[a:b] - 1)) * 100) if np.isfinite(fila[a:b]).any() else None)
                for a, b in TRAMOS_FILAS}
            res["ifus"][ifu] = d
            print(f"{c['clave']} IFU {ifu:02d}: med {d['todo']['mediana']:.5f}  σ_rob {d['todo']['sigma_robusta_rel']:.2e}  "
                  f">0.5% {d['todo']['frac_gt_0.5pc']:.2e} >1% {d['todo']['frac_gt_1pc']:.2e}  "
                  f"filas>500 max {d['perfil_filas_max_abs_pc']['500-4112']:.4f}%  "
                  f"Δancho {d['traza']['dancho_mediana_px']:+.3f} px  "
                  f"DQ solo ESO {d['dq']['solo_eso']}, solo nuestro {d['dq']['solo_nuestro']}", flush=True)
    return res, perf


def figuras(out: Path, titulo: str, resultados: dict, perfiles: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pre = f"{titulo}, " if titulo else ""
    for clave, p in perfiles.items():
        etiqueta = resultados[clave]["etiqueta"]
        dev = np.abs(np.array(p["mapas"]) - 1) * 100
        escala = max(0.02, float(np.nanpercentile(dev, 99)))
        fig, axs = plt.subplots(4, 6, figsize=(18, 13), constrained_layout=True)
        for i, ax in enumerate(axs.flat):
            im = ax.imshow((p["mapas"][i] - 1) * 100, origin="lower", cmap="RdBu_r", vmin=-escala, vmax=escala,
                           aspect="auto")
            ax.set_title(f"IFU {i + 1}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=axs, shrink=0.6, label="ours / ESO − 1  [%]  (32×32 px block medians)")
        misma = "same raw flats" if resultados[clave]["misma_entrada"] else "DIFFERENT raw flats"
        fig.suptitle(f"{pre}{etiqueta}: our MASTER_FLAT / ESO MASTER_FLAT ({misma})")
        fig.savefig(out / f"mapas_razon_{clave}.png", dpi=110)
        plt.close(fig)

    n = len(perfiles)
    fig, axs = plt.subplots(1, n, figsize=(7 * n, 4.5), constrained_layout=True, squeeze=False)
    for ax, (clave, p) in zip(axs[0], perfiles.items()):
        for prof in p["filas_mediana"]:
            ax.plot(np.arange(1, prof.size + 1), (prof - 1) * 100, lw=0.6, alpha=0.7)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{resultados[clave]['etiqueta']}", fontsize=10)
        ax.set_xlabel("CCD row (wavelength direction)")
    axs[0][0].set_ylabel("median over each CCD row of ours/ESO − 1  [%]")
    fig.suptitle(f"{pre}one line per IFU")
    fig.savefig(out / "perfil_lambda.png", dpi=120)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    ifus = np.arange(1, N_IFU + 1)
    for clave, res in resultados.items():
        et = res["etiqueta"]
        axs[0].plot(ifus, [res["ifus"][i]["interior"]["sigma_robusta_rel"] * 100 for i in ifus], "o-", label=et)
        for sec, marca in (("interior", "o-"), ("borde", "s--")):
            lo = [(res["ifus"][i][sec]["p0.1"] / res["ifus"][i][sec]["mediana"] - 1) * 100 for i in ifus]
            hi = [(res["ifus"][i][sec]["p99.9"] / res["ifus"][i][sec]["mediana"] - 1) * 100 for i in ifus]
            ln, = axs[1].plot(ifus, hi, marca, label=f"{et}, {'interior' if sec == 'interior' else 'edge'}")
            axs[1].plot(ifus, lo, marca, color=ln.get_color())
        axs[2].plot(ifus, [res["ifus"][i]["traza"]["dancho_max_abs_px"] for i in ifus], "o-", label=et)
    axs[0].set_ylabel("robust σ of ours/ESO, slice interior [%]")
    axs[0].set_yscale("log")
    axs[1].set_ylabel("0.1 and 99.9 percentiles of ours/ESO − 1  [%]"); axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_yscale("symlog", linthresh=0.1)
    axs[2].set_ylabel("max |Δ slice width| over slices and rows [px]")
    for ax in axs:
        ax.set_xlabel("IFU"); ax.legend(fontsize=7)
    fig.suptitle(f"{pre}our MASTER_FLAT against ESO's")
    fig.savefig(out / "resumen_por_ifu.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eso-dir", type=Path, required=True, help="carpeta con los M.MUSE.* procesados por ESO")
    ap.add_argument("--noche", action="append", default=[], metavar="DIR[=ETIQUETA]",
                    help="noche de nuestra reducción por noche; ESO con exactamente los mismos crudos")
    ap.add_argument("--entrada-distinta", action="append", default=[], metavar="DIR[=ETIQUETA]",
                    help="noche cuyo flat tiene otra entrada; ESO con más crudos en común (no valida nada)")
    ap.add_argument("--titulo", default="", help="prefijo de los títulos de las figuras")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.noche and not args.entrada_distinta:
        ap.error("hace falta al menos una --noche o --entrada-distinta")
    eso_dir = args.eso_dir.expanduser()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    resultados, perfiles = {}, {}
    for c in plan(eso_dir, args.noche, args.entrada_distinta):
        resultados[c["clave"]], perfiles[c["clave"]] = compara(eso_dir, c)
    (out / "resultados.json").write_text(json.dumps(resultados, indent=1, ensure_ascii=False))
    np.savez_compressed(out / "perfiles.npz", **{f"{k}__{q}": np.array(v[q]) for k, v in perfiles.items()
                                                 for q in ("filas_mediana", "nivel_nuestro_por_fila")})
    figuras(out, args.titulo, resultados, perfiles)
    print(f"escrito: {out / 'resultados.json'}, perfiles.npz y figuras")


if __name__ == "__main__":
    main()
