#!/usr/bin/env python
"""Dibuja las figuras del paper en PDF vectorial, a partir de los productos.

Una funcion por figura, cada una nombrada como el fichero que `paper/main.tex`
espera en `figures/`. Ninguna recalcula ciencia: todas leen el QC, la tabla o el
FITS que la etapa ya escribio, de modo que la figura no puede discrepar del
numero citado en el texto.

Que objeto se publica desde que run NO se decide aqui: sale de
`targets/<slug>.json` -> clave `paper` (`run`, `order`, `note`). Un literal como
el id de un run en `scripts/` hace que un objeto nuevo herede en silencio los
datos del primero (ver `tests/test_no_hardcoded_target.py`).

    python scripts/paper_figures.py                       # las siete, a paper/figures
    python scripts/paper_figures.py --figure null_distributions
    python scripts/paper_figures.py --outdir /tmp/figs --list
    python scripts/paper_figures.py --project-root ../MUSE-accretion-pipeline  # desde un worktree

`mdot_mass_plane` necesita ademas una compilacion de literatura en CSV
(`--literature`, por defecto `paper/literature_mdot.csv`): sin ella dibuja solo
las dos restricciones de este trabajo y lo avisa, porque inventar los puntos de
literatura seria inventar la comparacion que la figura existe para hacer.

`teff_corner` necesita los directorios de `scripts/teff_bayes.py ajusta` con las
cadenas (`--teff-chains DIR`, repetible: uno por rejilla). No son productos de la
cadena y no viven en runs/, asi que no hay directorio por defecto: sin ellos para.

Desde la decisión 5 del autor (2026-11-05), las cifras del paper son las del peso por banda (`--banda-una-vez`):
salen de las mismas carpetas dentro del conjunto con peso de `scripts/cadenas_con_peso.py`
(~/muse_sesion_20261105/cadenas_con_peso/<la ruta de siempre bajo el home>), y las carpetas de siempre dan la
forma sin peso, que el paper da entre paréntesis donde cambia. Un conjunto que mezcle las dos formas hace parar el
script (`teff_bayes.forma_peso`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musepipe.models.case_b import case_b_ratio  # noqa: E402

#: raiz del proyecto que CONTIENE `runs/`. Es el repo salvo que se dibuje desde
#: un worktree, que no lleva los runs: `--project-root` la apunta al clon que si.
PROYECTO = ROOT

#: anchos de columna de A&A (aa.cls): `\hsize` en dos columnas y `figure*`.
ANCHO_COL_IN = 88.0 / 25.4
ANCHO_DOBLE_IN = 180.0 / 25.4

#: Halpha en reposo, en aire. El mismo valor que usa E1 (`h01` line.rest_A).
HALPHA_A = 6562.8
#: Hbeta en reposo, en aire; el mismo que el catalogo de lineas de G2.
HBETA_A = 4861.33
#: razon intrinseca Halpha/Hbeta del caso B, de la tabla de Storey & Hummer
#: (1995) que versiona `musepipe/models/case_b_sh95.json`, en el nodo
#: T = 10^4 K, n_e = 10^2 cm^-3 (2.863). Es una SUPOSICION, no una medida: se
#: dibuja para ensenar donde caeria Hbeta sin extincion diferencial, y va
#: rotulada. Hasta el 2026-10-12 era un literal 2.86 atribuido a otro nodo.
CASO_B_HA_HB = case_b_ratio("Halpha", "Hbeta", temperature_K=1.0e4, density_cm3=1.0e2)

#: un color por objeto, asignado por el orden declarado en `targets/`.
COLOR_OBJETO = ("#1f77b4", "#d62728")
#: un color por metodo de extraccion, estable entre figuras.
COLOR_METODO = {
    "aperture": "#1f77b4",
    "optimal_ls": "#ff7f0e",
    "optimal_psfsub": "#2ca02c",
    "psffit": "#d62728",
    "sgf": "#9467bd",
    "lpm": "#8c564b",
}
#: como se escriben los metodos en el paper.
NOMBRE_METODO = {
    "aperture": "aperture",
    "optimal_ls": "optimal (LS bkg)",
    "optimal_psfsub": "optimal (PSF-sub)",
    "psffit": "PSF fitting",
    "sgf": "SGF",
    "lpm": "LPM",
}

MSUN_A_MJUP = 1047.5655


def estilo_aa():
    """Tipografia y grosores de A&A. Type 42 para que el PDF lleve el texto."""
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 0.9,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


# --------------------------------------------------------------------------
# procedencia: que objeto, que run, como se llama en el texto
# --------------------------------------------------------------------------

class Objeto:
    """Un objeto del paper con su run de publicacion ya resuelto."""

    def __init__(self, slug: str, ficha: dict):
        bloque = ficha.get("paper")
        if not bloque or not bloque.get("run"):
            raise SystemExit(
                f"targets/{slug}.json no declara `paper.run`: sin el no se sabe "
                "sobre que run se publica este objeto."
            )
        self.slug = slug
        # `paper.display` es la tipografia del paper (companero en minuscula);
        # `display_name` es la del registro, y hay un test que la fija.
        self.nombre = bloque.get("display") or ficha.get("display_name", slug)
        self.run_id = bloque["run"]
        self.orden = int(bloque.get("order", 99))
        self.nota = bloque.get("note", "")
        # Segunda epoca, si el objeto la declara. Sale de `targets/<slug>.json`
        # y NUNCA de un literal aqui (`tests/test_no_hardcoded_target.py`).
        self.run_2a_epoca = bloque.get("second_epoch_run")
        self.spt_source_dir = bloque.get("spt_source_dir")
        # La primaria se nombra DECLARADA, no derivada del nombre del companero:
        # recortar el ultimo token daba «ROXs 42B A», y la primaria de ese
        # sistema no es una estrella A sino la binaria sin resolver ROXs 42B.
        self.nombre_primaria = ficha.get("primary_display_name")
        # La fuente de campo que B3 mide (en ROXs 42B, la estrella de fondo cc1) se
        # rotula con la etiqueta que declara el objeto, no con un literal aqui.
        self.etiqueta_fuente_campo = (((ficha.get("field_notes") or {}).get("background_source") or {})
                                      .get("label"))
        self.run_dir = PROYECTO / "runs" / self.run_id
        if not self.run_dir.is_dir():
            raise SystemExit(f"no existe runs/{self.run_id} (objeto {slug})")

    # -- rutas ------------------------------------------------------------
    def etapa(self, nombre: str, *, run_id: str | None = None) -> Path:
        raiz = PROYECTO / "runs" / run_id if run_id else self.run_dir
        p = raiz / "stages" / nombre
        if not p.exists():
            raise SystemExit(f"falta {p} — {self.nombre} no tiene ese producto")
        return p

    def tabla(self, nombre: str) -> Path:
        p = self.run_dir / "tables" / nombre
        if not p.exists():
            raise SystemExit(f"falta {p} — {self.nombre} no tiene esa tabla")
        return p

    # -- lecturas ---------------------------------------------------------
    def qc(self, nombre: str) -> dict:
        return json.loads(self.etapa(nombre).read_text())

    def filas(self, nombre: str) -> list[dict]:
        with open(self.tabla(nombre), newline="") as fh:
            return list(csv.DictReader(fh))

    @property
    def config(self) -> dict:
        return json.loads((self.run_dir / "config" / "config.json").read_text())["config"]


def objetos_del_paper() -> list[Objeto]:
    fichas = sorted((ROOT / "targets").glob("*.json"))
    if not fichas:
        raise SystemExit("no hay targets/*.json: el registro de objetos esta vacio")
    salida = []
    for f in fichas:
        ficha = json.loads(f.read_text())
        if "paper" in ficha:
            salida.append(Objeto(f.stem, ficha))
    if not salida:
        raise SystemExit(
            "ningun targets/*.json declara la clave `paper`: declara ahi el run "
            "de publicacion de cada objeto antes de dibujar."
        )
    return sorted(salida, key=lambda o: o.orden)


def _color(i: int) -> str:
    return COLOR_OBJETO[i % len(COLOR_OBJETO)]


def _espectro(obj: Objeto, metodo: str, *, cual: str = "object", run_id: str | None = None):
    """`(wave_A, flux, err_total, escala_cgs)` del espectro calibrado de D2.

    `cual` elige compañero (`object`) o primaria (`star`); `run_id` permite leer
    otra epoca del MISMO objeto, declarada en `targets/<slug>.json`.

    La unidad viaja con el dato: se resuelve con `musepipe.io`, sin default.
    """
    from astropy.io import fits

    from musepipe.io import resolve_flux_unit

    with fits.open(obj.etapa(f"spec_calibrated_{metodo}_{cual}.fits", run_id=run_id)) as hdul:
        t = hdul["SPECTRUM"]
        wave = np.asarray(t.data["wave_A"], dtype=float)
        flux = np.asarray(t.data["flux"], dtype=float)
        err = np.asarray(t.data["flux_err_total"], dtype=float)
        bunit = t.header.get("BUNIT")
    cfg = obj.config if run_id is None else json.loads(
        (PROYECTO / "runs" / run_id / "config" / "config.json").read_text())["config"]
    escala, _ = resolve_flux_unit(cfg, bunit=bunit)
    return wave, flux, err, escala


# --------------------------------------------------------------------------
# Fig. fov_redband — imagenes de banda roja de los dos sistemas
# --------------------------------------------------------------------------

def fov_redband(objetos, out: Path):
    """Colapso en la banda roja de cada cubo, con las dos posiciones marcadas.

    La banda es la que B3 uso para localizar (`companion.band_used_A`), no una
    elegida aqui: es la que sostiene la posicion que se dibuja.
    """
    from astropy.io import fits
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, len(objetos), figsize=(ANCHO_DOBLE_IN, 3.5))
    axes = np.atleast_1d(axes)

    for ax, obj in zip(axes, objetos):
        qc = obj.qc("stage01c_qc.json")
        pix = float(qc["pixel_scale_arcsec"])
        banda = qc["companion"]["band_used_A"]
        py, px = qc["primary"]["pos_yx"]
        cy, cx = qc["companion"]["pos_yx"]
        norte = float(qc["wcs_orientation"]["north_angle_deg"])

        with fits.open(obj.etapa("stage01_cropped_cube_stack.fits")) as hdul:
            wave = np.asarray(hdul["WAVELENGTH"].data, dtype=float)
            sel = (wave >= banda[0]) & (wave <= banda[1])
            cubo = np.asarray(hdul["CUBES"].data[0], dtype=np.float32)
            img = np.nanmedian(cubo[sel], axis=0)

        ny, nx = img.shape
        # ejes en segundos de arco relativos a la primaria
        ext = [(-0.5 - px) * pix, (nx - 0.5 - px) * pix,
               (-0.5 - py) * pix, (ny - 0.5 - py) * pix]

        pos = img[np.isfinite(img) & (img > 0)]
        vmax = float(np.nanpercentile(pos, 99.99))
        vmin = max(float(np.nanpercentile(pos, 40.0)), vmax * 1e-5)
        ax.imshow(img, origin="lower", extent=ext, cmap="magma",
                  norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")

        dx = (cx - px) * pix
        dy = (cy - py) * pix
        ax.plot(0.0, 0.0, marker="+", color="white", ms=6, mew=1.0)
        ax.add_patch(Circle((dx, dy), 0.09, fill=False, color="#00e5ff", lw=0.8))
        ax.annotate("b", (dx, dy), textcoords="offset points", xytext=(7, 5),
                    color="#00e5ff", fontsize=7.5)
        # La primaria es «AB» cuando el run declara la binaria sin resolver (C1 la ajusta
        # con dos componentes): poner «A» la hacia pasar por una estrella sola.
        binaria = bool(obj.config.get("e01_binary_companion"))
        ax.annotate("AB" if binaria else "A", (0.0, 0.0), textcoords="offset points",
                    xytext=(6, 4), color="white", fontsize=7.5)
        fuente = qc.get("field_source")
        if fuente:
            fy, fx = fuente["pos_yx"]
            fdx, fdy = (fx - px) * pix, (fy - py) * pix
            ax.add_patch(Circle((fdx, fdy), 0.07, fill=False, color="white", lw=0.6, ls=":"))
            if obj.etiqueta_fuente_campo:
                ax.annotate(obj.etiqueta_fuente_campo, (fdx, fdy), textcoords="offset points",
                            xytext=(5, -9), color="white", fontsize=6.5)

        # barra de escala de 0.5" abajo a la izquierda
        x0 = ext[0] + 0.10 * (ext[1] - ext[0])
        y0 = ext[2] + 0.08 * (ext[3] - ext[2])
        ax.plot([x0, x0 + 0.5], [y0, y0], color="white", lw=1.4, solid_capstyle="butt")
        ax.text(x0 + 0.25, y0 + 0.03 * (ext[3] - ext[2]), r'$0.5^{\prime\prime}$',
                color="white", ha="center", fontsize=7)

        # Brujula: las direcciones se piden a la MISMA funcion de B3 que coloca
        # al compañero en este panel, `pixel_offset_from_sep_pa`, en vez de
        # rehacer la trigonometria aqui. Rehecha, estaba 180 deg girada en los
        # dos objetos: la convencion de B3 pone el Norte en -y cuando
        # `north_angle_deg` es 0, y la brujula lo ponia en +y, de modo que un
        # lector que comprobase el PA publicado del compañero contra el dibujo
        # no habria encontrado 240 deg sino ~60. Con esto no pueden discrepar:
        # si B3 cambia de convencion, la brujula la sigue.
        from musepipe.stages.stage01c_localize import pixel_offset_from_sep_pa

        cxp = ext[1] - 0.16 * (ext[1] - ext[0])
        cyp = ext[3] - 0.20 * (ext[3] - ext[2])
        largo = 0.055 * (ext[1] - ext[0])
        for pa_deg, etq in ((0.0, "N"), (90.0, "E")):
            vy, vx = pixel_offset_from_sep_pa(1.0, pa_deg, pix, norte)
            norma = math.hypot(vx, vy)
            ux, uy = vx / norma * largo, vy / norma * largo
            ax.annotate("", xy=(cxp + ux, cyp + uy), xytext=(cxp, cyp),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=0.7,
                                        mutation_scale=6))
            ax.text(cxp + 1.35 * ux, cyp + 1.35 * uy, etq, color="white",
                    ha="center", va="center", fontsize=6.5)

        ax.set_title(f"{obj.nombre}   ({banda[0]:.0f}$-${banda[1]:.0f}" r"$\,\mathrm{\AA}$)")
        ax.set_xlabel("offset from primary (arcsec)")
        ax.set_ylabel("offset from primary (arcsec)")
        ax.set_aspect("equal")

    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. spectra_halpha — espectros del companero alrededor de Halpha
# --------------------------------------------------------------------------

def spectra_halpha(objetos, out: Path, metodos=("aperture", "optimal_ls", "psffit"),
                   media_ventana_A=45.0):
    """Espectros calibrados de D2 en la ventana de Halpha, tres metodos.

    La banda sombreada es `flux_err_total` (estadistico conservador + los
    sistematicos de C1/A3/A4 en cuadratura) del metodo canonico, no de los tres:
    solaparlas oculta las lineas.
    """
    fig, axes = plt.subplots(1, len(objetos), figsize=(ANCHO_DOBLE_IN, 2.6))
    axes = np.atleast_1d(axes)
    canonico = metodos[-1]

    for ax, obj in zip(axes, objetos):
        lo, hi = [], []
        for metodo in metodos:
            wave, flux, err, escala = _espectro(obj, metodo)
            sel = np.abs(wave - HALPHA_A) <= media_ventana_A
            w = wave[sel]
            f = flux[sel] * escala * 1e18
            e = err[sel] * escala * 1e18
            if metodo == canonico:
                ax.fill_between(w, f - e, f + e, color=COLOR_METODO[metodo],
                                alpha=0.22, lw=0)
                lo.append(np.nanmin(f - e))
            lo.append(np.nanmin(f))
            hi.append(np.nanmax(f))
            ax.plot(w, f, color=COLOR_METODO[metodo], lw=0.8,
                    label=NOMBRE_METODO[metodo])

        # El pico de un metodo salia recortado por el borde del panel: el rango
        # se fija con lo dibujado, no con el autoscale.
        y0, y1 = min(lo), max(hi)
        margen = 0.08 * (y1 - y0)
        ax.set_ylim(y0 - margen, y1 + margen)
        ax.axvline(HALPHA_A, color="0.35", lw=0.5, ls=":")
        ax.set_title(obj.nombre)
        ax.set_xlabel(r"Wavelength ($\mathrm{\AA}$, barycentric)")
        ax.set_xlim(HALPHA_A - media_ventana_A, HALPHA_A + media_ventana_A)
        ax.legend(loc="upper left", handlelength=1.4)

    axes[0].set_ylabel(r"$F_\lambda$ ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ "
                       r"$\mathrm{\AA}^{-1}$)")
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. full_spectra — los dos espectros de D2, de punta a punta
# --------------------------------------------------------------------------

def full_spectra(objetos, out: Path, metodo="psffit", suavizado=41):
    """Primaria y compañero en TODO el rango, con su error y lo que lo estropea.

    Los productos definitivos de D2 son los espectros, antes que el estudio de
    Halpha, y hasta ahora el paper solo los enseñaba por ventanas de 90 A. Aqui
    van enteros y canal a canal, con:

    - la banda de \\pm1\\sigma del presupuesto total (la misma de la Fig. de Halpha);
    - las **bandas telúricas** con su profundidad medida por A3, que es lo que
      explica los huecos del rojo sin que el lector tenga que adivinarlo;
    - el **hueco del láser AO** (5780-6050 A), donde no hay dato: sombrearlo es
      obligatorio, porque ahi el flujo vale 0 y no NaN;
    - las líneas de acrecion del catalogo de G2, para situar Halpha entre ellas.

    La curva gruesa es una mediana movil; la fina, el dato canal a canal. La
    primaria y el compañero van en paneles distintos porque se llevan tres
    ordenes de magnitud.

    Una **columna por objeto**: dibujar solo `objetos[0]` dejaba fuera del paper
    el espectro completo del segundo compañero, que existe y tiene S/N (~8.7 en
    la mediana del continuo de 8000-9300 A, la misma que el primero).
    """
    from musepipe.paper_spectrum import AO_LASER_WINDOW_A, accretion_lines
    from musepipe.telluric_lines import TELLURIC_BANDS

    fig, axes = plt.subplots(2, len(objetos), sharex=True, squeeze=False,
                             figsize=(ANCHO_DOBLE_IN, 4.6))
    lineas = [l for l in accretion_lines() if l["kind"].startswith("accretion")]
    bordes = []

    for j, obj in enumerate(objetos):
        if not obj.nombre_primaria:
            raise SystemExit(
                f"targets/{obj.slug}.json no declara `primary_display_name`: sin "
                "el no se sabe como se llama la estrella de este panel."
            )
        for i, (cual, etq) in enumerate((("star", f"{obj.nombre_primaria} (primary)"),
                                         ("object", f"{obj.nombre} (companion)"))):
            ax = axes[i][j]
            wave, flux, err, escala = _espectro(obj, metodo, cual=cual)
            f = flux * escala * 1e18
            e = err * escala * 1e18
            # sin dato en el hueco del laser: alli el flujo vale 0, no NaN
            hueco = (wave >= AO_LASER_WINDOW_A[0]) & (wave <= AO_LASER_WINDOW_A[1])
            f = np.where(hueco, np.nan, f); e = np.where(hueco, np.nan, e)
            for b in TELLURIC_BANDS:
                gris = {"strong": "0.82", "moderate": "0.90"}.get(b.get("severity"), "0.955")
                ax.axvspan(b["lo_A"], b["hi_A"], color=gris, lw=0, zorder=0)
            ax.axvspan(*AO_LASER_WINDOW_A, color="#ffd9d9", lw=0, zorder=0)
            ax.fill_between(wave, f - e, f + e, color=COLOR_METODO[metodo], alpha=0.20, lw=0, zorder=2)
            ax.plot(wave, f, color=COLOR_METODO[metodo], lw=0.25, alpha=0.55, zorder=3)
            ax.plot(wave, _mediana_movil(f, suavizado), color="0.10", lw=0.7, zorder=4)
            finito = np.isfinite(f)
            lo, hi = np.nanpercentile(f[finito], [0.5, 99.8])
            ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.30 * (hi - lo))
            for l in lineas:
                ax.axvline(l["wave_A"], color="0.45", lw=0.4, ls=":", zorder=1)
            ax.set_title(etq, fontsize=8)
            if j == 0:
                ax.set_ylabel(r"$F_\lambda$ ($10^{-18}$ cgs)")
            bordes.append((float(np.nanmin(wave)), float(np.nanmax(wave))))

    for ax in axes[-1]:
        ax.set_xlabel(r"Wavelength ($\mathrm{\AA}$, barycentric)")
    # el eje x es comun (sharex): un solo rango, el que cubren los dos cubos
    axes[-1][0].set_xlim(min(b[0] for b in bordes), max(b[1] for b in bordes))
    fig.subplots_adjust(hspace=0.22, wspace=0.20)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. primary_variability — la primaria cambia entre noches, la compañera no
# --------------------------------------------------------------------------

def _continuo_local(wave, flux, centro_A, media_ventana_A, excluir_A):
    """Mediana del continuo en la ventana, excluyendo el entorno de la linea."""
    sel = (np.abs(wave - centro_A) <= media_ventana_A) & (np.abs(wave - centro_A) > excluir_A)
    return float(np.nanmedian(flux[sel])) if np.any(sel) else np.nan


def primary_variability(objetos, out: Path, media_ventana_A=45.0):
    """Halpha de la primaria y del compañero en las dos epocas del mismo objeto.

    Es la figura del argumento de la luz dispersada: la primaria cambia entre
    noches y el compañero no la sigue. Solo se dibuja para los objetos que
    declaran `second_epoch_run` en `targets/<slug>.json`.

    La primaria va **normalizada a su propio continuo**: entre las dos noches
    cambian tambien las condiciones, asi que un F_lambda absoluto mezclaria la
    variacion de la linea con la de la transmision. Normalizado, lo que se ve es
    la anchura equivalente, que es la cantidad robusta.

    El panel del compañero lleva su banda de +-1 sigma en las dos noches, que es
    lo que deja ver que la segunda **no tiene sensibilidad** a la linea: no
    ensena que el compañero no varie, ensena que esa noche no puede decirlo.
    """
    objs = [o for o in objetos if o.run_2a_epoca]
    if not objs:
        raise SystemExit("ningun objeto declara `second_epoch_run` en targets/")
    obj = objs[0]
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_DOBLE_IN, 2.7))

    epocas = [("first night", None, "#1f77b4"), ("second night", obj.run_2a_epoca, "#d62728")]

    # --- panel a: la primaria, normalizada a su continuo
    ax = axes[0]
    for etq, run_id, color in epocas:
        wave, flux, _err, escala = _espectro(obj, "psffit", cual="star", run_id=run_id)
        sel = np.abs(wave - HALPHA_A) <= media_ventana_A
        base = _continuo_local(wave, flux, HALPHA_A, media_ventana_A, 4.0)
        ax.plot(wave[sel], flux[sel] / base, color=color, lw=0.9, label=etq)
    ax.axhline(1.0, color="0.6", lw=0.5, ls="-")
    ax.axvline(HALPHA_A, color="0.35", lw=0.5, ls=":")
    ax.set_title(f"{obj.nombre.rsplit(' ', 1)[0]} A (primary)")
    ax.set_ylabel("normalised flux")

    # --- panel b: el compañero, en flujo, con su error
    ax = axes[1]
    for etq, run_id, color in epocas:
        wave, flux, err, escala = _espectro(obj, "psffit", cual="object", run_id=run_id)
        sel = np.abs(wave - HALPHA_A) <= media_ventana_A
        w = wave[sel]; f = flux[sel] * escala * 1e18; e = err[sel] * escala * 1e18
        ax.fill_between(w, f - e, f + e, color=color, alpha=0.20, lw=0)
        ax.plot(w, f, color=color, lw=0.9, label=etq)
    ax.axhline(0.0, color="0.6", lw=0.5, ls="-")
    ax.axvline(HALPHA_A, color="0.35", lw=0.5, ls=":")
    ax.set_title(f"{obj.nombre} (companion)")
    ax.set_ylabel(r"$F_\lambda$ ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$)")

    for ax in axes:
        ax.set_xlim(HALPHA_A - media_ventana_A, HALPHA_A + media_ventana_A)
        ax.set_xlabel(r"Wavelength ($\mathrm{\AA}$, barycentric)")
        ax.legend(loc="upper left", handlelength=1.4)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figs. template_comparison y companion_type — el tipo del compañero (G3)
# --------------------------------------------------------------------------

def _g3_template_fit(obj: Objeto):
    """El ajuste de plantillas de G3, del directorio que el objeto DECLARA.

    `paper.spt_source_dir` en `targets/<slug>.json`. Sin el se cae al mas
    reciente, pero avisando: elegir por orden alfabetico entre varios reintentos
    archivados es como se acaba publicando el de otra cosecha.
    """
    stages = obj.run_dir / "stages"
    declarado = obj.spt_source_dir
    if declarado:
        p = stages / declarado / "g3_template_fit.json"
        if not p.exists():
            raise SystemExit(f"{obj.nombre}: targets declara spt_source_dir={declarado} y no existe {p}")
        return json.loads(p.read_text()), p.parent
    cands = sorted(stages.glob("g3_real_*/g3_template_fit.json")) + sorted(stages.glob("g3_template_fit.json"))
    if not cands:
        raise SystemExit(f"{obj.nombre}: no hay g3_template_fit.json en runs/{obj.run_id}")
    print(f"  AVISO: {obj.nombre} no declara `paper.spt_source_dir`; se usa {cands[-1].parent.name}")
    return json.loads(cands[-1].read_text()), cands[-1].parent


#: un color por biblioteca de plantillas de G3, estable entre figuras
#: (`template_comparison` y `companion_type`). Paleta validada con el
#: validador de dataviz (--pairs all: CVD y vision normal pasan; el ambar pide
#: rotulo visible, y todas las curvas llevan rotulo y marcador propio).
COLOR_BIBLIOTECA = {
    "templates_young": "#c0392b",
    "templates_field": "#1f5fa8",
    "templates_young_lateM_xshooter": "#d08a00",
    "templates_xshyne_L_xshooter": "#1a9a8a",
}
MARCA_BIBLIOTECA = {
    "templates_young": "o",
    "templates_field": "s",
    "templates_young_lateM_xshooter": "D",
    "templates_xshyne_L_xshooter": "^",
}
#: como se nombra cada biblioteca en el paper (cita corta).
NOMBRE_BIBLIOTECA = {
    "templates_young": "Manara+13,17 (young)",
    "templates_field": "Kesseli+17 (field)",
    "templates_young_lateM_xshooter": "X-shooter young late-M",
    "templates_xshyne_L_xshooter": "X-SHYNE L (10–200 Myr)",
}


def _nombre_bib(nombre: str) -> str:
    return NOMBRE_BIBLIOTECA.get(nombre, nombre)


def _color_bib(nombre: str, i: int) -> str:
    return COLOR_BIBLIOTECA.get(nombre, _color(i))


def _g3_config(obj: Objeto, raiz: Path) -> dict:
    """El config con el que CORRIO el G3 que se dibuja.

    Un G3 archivado deja `config_usado.json` a su lado; uno en la raiz de
    `stages/` corrio con el config del run. Se completa como lo hace
    `run_stage_g3_template_fit` (`run_id`, `project_root`).
    """
    usado = raiz / "config_usado.json"
    cfg = dict(json.loads(usado.read_text())["config"]) if usado.exists() else dict(obj.config)
    cfg["run_id"] = obj.run_id
    cfg["project_root"] = str(PROYECTO)
    return cfg


_G3_MODELOS: dict = {}


def _g3_modelos(obj: Objeto) -> dict:
    """El mejor modelo de CADA biblioteca, preparado por el mismo camino que G3.

    Para cada prueba de `library_tests` se reconstruye el espectro binado de la
    bondad de ajuste con `_Spectra` de la etapa (mascara D9 + telúricas propias
    de la biblioteca, y el DATO degradado si la biblioteca es mas gruesa que
    MUSE: Kesseli), y se prepara la plantilla ganadora del nativo
    (`binned_gof.native_best_object`) con `prepare_template_base` (marco al del
    dato, degradacion a la resolucion de la prueba) al A_V de su propio ajuste
    binado y con la escala analitica. El chi2_nu que sale se COMPRUEBA contra el
    del JSON: si no coincide, el dato del disco ya no es el que se ajusto y la
    figura no se dibuja.
    """
    if obj.slug in _G3_MODELOS:
        return _G3_MODELOS[obj.slug]
    from musepipe.models.extinction import CCMExtinction
    from musepipe.models.fit import _best_scale_chi2
    from musepipe.models.libraries import data_frame
    from musepipe.models.observed import fit_spectrum_from_inputs, load_fit_inputs
    from musepipe.models.prep import apply_extinction, prepare_template_base
    from musepipe.models.template_fit import declared_prep_kwargs
    from musepipe.paths import RunPaths
    from musepipe.stages.stage_g3_template_fit import _build_libraries, _Spectra

    tf, raiz = _g3_template_fit(obj)
    cfg = _g3_config(obj, raiz)
    lsf = float(cfg["h01_lsf_fwhm_A"])
    ext = CCMExtinction(rv=float(cfg.get("h03_rv_extinction", 3.1)),
                        citation=cfg.get("h03_extinction_law_citation", "Cardelli+1989"))
    dframe = data_frame(cfg)
    n_gof = int(tf.get("gof_bin_channels") or cfg.get("g3_gof_bin_channels", 20))
    rp = RunPaths.from_project_root(obj.run_id, PROYECTO)
    inputs = load_fit_inputs(cfg, rp)
    rango = cfg.get("g3_fit_wave_range_A")
    if not rango:
        raise SystemExit(f"{obj.nombre}: el config de G3 no declara g3_fit_wave_range_A")
    rango = [float(rango[0]), float(rango[1])]
    maxfrac = float(cfg.get("g3_fit_bin_max_masked_frac", 0.5))
    libs = {lib.name: lib for lib in _build_libraries(cfg)}
    # el dato a MUSE en bins de 25 A, con solo la mascara D9 (la referencia negra)
    ref = fit_spectrum_from_inputs(inputs, n_channels=n_gof, wave_range=rango,
                                   max_masked_frac=maxfrac)
    salida = {"tf": tf, "raiz": raiz, "inputs": inputs, "rango": rango, "ref": ref,
              "n_gof": n_gof, "libs": {}}
    for nombre, prueba in tf["library_tests"].items():
        gof = prueba["binned_gof"]
        lib = libs.get(nombre)
        if lib is None:
            raise SystemExit(f"{obj.nombre}: G3 probo {nombre} y el config ya no la declara")
        sp = _Spectra([lib], lsf=lsf, inputs=inputs, fs_native=None, cfg=cfg,
                      wave_range=rango)
        fs = sp.get(n_gof)
        code = float(prueba["native_type"]["spt_best_code"])
        item = next(((c, p, m) for c, p, m in lib.entries()
                     if float(c) == code and m.get("object", Path(p).stem) == gof["native_best_object"]),
                    None)
        if item is None:
            raise SystemExit(f"{obj.nombre}: {nombre} no tiene {gof['native_best_object']}")
        tmpl = lib.load_entry(*item)
        wave = np.asarray(fs.wave_bin, float)
        flux = np.asarray(fs.flux_bin, float)
        err = np.asarray(fs.err_bin, float)
        base, _ = prepare_template_base(tmpl, wave, lsf_fwhm_A=lsf, target_fwhm_A=sp.model_target,
                                        **declared_prep_kwargs(tmpl, dframe))
        av = float(gof["av_native_best"])
        modelo = apply_extinction(base, wave, ext, av)
        good = np.isfinite(flux) & np.isfinite(err) & (err > 0) & np.isfinite(modelo)
        inv_var = np.where(good, 1.0 / np.where(err > 0, err, 1.0) ** 2, 0.0)
        escala, chi2 = _best_scale_chi2(flux, np.where(good, modelo, np.nan), inv_var)
        ndof = max(1.0, float(good.sum()) - 2.0)
        chi2_red = chi2 / ndof
        esperado = float(gof["chi2_red_native_best"])
        if not math.isclose(chi2_red, esperado, rel_tol=2e-3):
            raise SystemExit(
                f"{obj.nombre}/{nombre}: el chi2_nu reconstruido ({chi2_red:.4f}) no es el "
                f"del G3 ({esperado:.4f}): el dato o la biblioteca cambiaron desde el ajuste")
        salida["libs"][nombre] = {
            "wave": wave, "flux": flux, "err": err, "modelo": escala * modelo,
            "resid": np.where(good, (flux - escala * modelo) / err, np.nan),
            "chi2_red": chi2_red, "umbral": gof.get("threshold"), "pasa": gof.get("pass"),
            "spt": gof["native_best_spt"], "objeto": gof["native_best_object"], "av": av,
            "degradado": bool(prueba["resolution"].get("data_degraded")),
            "bandas_extra": [(float(b["lo_A"]), float(b["hi_A"])) for b in
                             prueba["resolution"].get("telluric_bands_masked_in_data", [])],
            "native": prueba["native_type"],
        }
    _G3_MODELOS[obj.slug] = salida
    return salida


def _tramos(wave, mascara):
    """Intervalos [lo, hi] contiguos donde `mascara` es True (medio canal de margen)."""
    wave = np.asarray(wave, float)
    m = np.asarray(mascara, bool)
    if not m.any():
        return []
    dl = np.gradient(wave)
    bordes = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    ini, fin = np.nonzero(bordes == 1)[0], np.nonzero(bordes == -1)[0] - 1
    return [(wave[a] - 0.5 * dl[a], wave[b] + 0.5 * dl[b]) for a, b in zip(ini, fin)]


def _sombrear_excluido(ax, g, *, extra=True, ancho_min_A=0.0):
    """Gris: lo que G3 excluye para todas las bibliotecas (mascara D9: canales
    malos, ventanas de linea, bandas teluricas). Rayado: las bandas que solo se
    excluyen para las bibliotecas X-shooter sin correccion telurica."""
    lo, hi = g["rango"]
    w, m = g["inputs"]["wave"], g["inputs"]["mask"]
    sel = (w >= lo) & (w <= hi)
    for a, b in _tramos(w[sel], m[sel]):
        # un canal malo suelto no se ve y solo emborrona: se sombrea desde
        # `ancho_min_A` (las ventanas de linea miden +-300 km/s, ~13 A)
        if b - a >= ancho_min_A:
            ax.axvspan(a, b, color="0.88", lw=0, zorder=0)
    if not extra:
        return
    vistas = set()
    for d in g["libs"].values():
        for a, b in d["bandas_extra"]:
            if (a, b) in vistas or b < lo or a > hi:
                continue
            vistas.add((a, b))
            ax.axvspan(max(a, lo), min(b, hi), facecolor="none", edgecolor="0.70",
                       hatch="////", lw=0, zorder=0)


def _con_huecos(x, *ys, factor=1.6):
    """Inserta NaN donde faltan bins, para que una linea no cruce lo excluido."""
    x = np.asarray(x, float)
    if x.size < 3:
        return (x, *ys)
    dx = np.diff(x)
    salto = np.nonzero(dx > factor * np.median(dx))[0]
    xo = np.insert(x, salto + 1, np.nan)
    return (xo, *[np.insert(np.asarray(y, float), salto + 1, np.nan) for y in ys])


def template_comparison(objetos, out: Path, ancho_min_sombra_A=5.0):
    """El compañero contra la MEJOR plantilla de cada biblioteca, y donde falla.

    Una columna por objeto. Arriba, el espectro en el rango del ajuste de G3:
    muestreo nativo en gris claro y los bins de 25 A de la bondad de ajuste en
    negro, con el mejor modelo (el ganador del nativo) de cada biblioteca
    preparado exactamente como en el ajuste (`_g3_modelos`). Kesseli se compara
    con el DATO degradado a su resolucion (Q2): esos bins van aparte, huecos y
    en su color, y su residuo es contra ellos. Abajo, (dato - modelo)/sigma por
    bin y biblioteca, con la banda de +-1. Nada se suaviza mas alla del ajuste.
    Ninguna pasa el umbral calibrado, y el rotulo lo dice con los dos numeros.
    """
    from matplotlib.patches import Patch

    n = len(objetos)
    fig = plt.figure(figsize=(ANCHO_DOBLE_IN, 4.6))
    gs = fig.add_gridspec(2, n, height_ratios=[2.0, 1.45], hspace=0.0, wspace=0.17)
    entradas = {}
    for i, obj in enumerate(objetos):
        g = _g3_modelos(obj)
        _, _, _, escala = _espectro(obj, "psffit")
        k = escala * 1e18
        lo, hi = g["rango"]
        ax = fig.add_subplot(gs[0, i])
        axr = fig.add_subplot(gs[1, i], sharex=ax)
        for a in (ax, axr):
            _sombrear_excluido(a, g, ancho_min_A=ancho_min_sombra_A)

        w, f, msk = g["inputs"]["wave"], g["inputs"]["flux"], g["inputs"]["mask"]
        sel = (w >= lo) & (w <= hi)
        h, = ax.plot(w[sel], np.where(msk[sel], np.nan, f[sel] * k), color="0.75", lw=0.3,
                     zorder=1)
        entradas.setdefault("native sampling (fitted channels)", h)
        ref = g["ref"]
        h = ax.errorbar(ref.wave_bin, ref.flux_bin * k, yerr=ref.err_bin * k, fmt="o", ms=1.5,
                        color="0.05", elinewidth=0.5, capsize=0, zorder=4)
        entradas.setdefault(f"data, {g['n_gof']}-channel (25 " r"$\mathrm{\AA}$) bins", h)

        propias = []
        for j, (nombre, d) in enumerate(g["libs"].items()):
            c = _color_bib(nombre, j)
            mk = MARCA_BIBLIOTECA.get(nombre, "o")
            if d["degradado"]:
                h, = ax.plot(d["wave"], d["flux"] * k, ls="none", marker="o", ms=2.3, mfc="none",
                             mec=c, mew=0.5, zorder=3)
                entradas.setdefault(f"data degraded to {_nombre_bib(nombre).split(' (')[0]} "
                                    "resolution, 25 " r"$\mathrm{\AA}$ bins", h)
            xm, ym = _con_huecos(d["wave"], d["modelo"] * k)
            h, = ax.plot(xm, ym, color=c, lw=0.9, zorder=5)
            entradas.setdefault(_nombre_bib(nombre), h)
            xr, yr = _con_huecos(d["wave"], d["resid"])
            axr.plot(xr, yr, lw=0.55, color=c, marker=mk, ms=2.0, mew=0, zorder=3)
            rel = "\\leq" if d["pasa"] else ">"
            txt = (f"{d['spt']} ({d['objeto']})" + (", degr." if d["degradado"] else "")
                   + f": $\\chi^2_\\nu = {d['chi2_red']:.1f} {rel} {d['umbral']:.2f}$")
            propias.append((Line2D([], [], color=c, lw=0.9, marker=mk, ms=2.5, mew=0), txt))
        axr.axhspan(-1, 1, color="0.62", alpha=0.35, lw=0, zorder=1)
        # sin el tick de arriba: chocaba con el rotulo inferior del panel de flujo
        axr.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, prune="upper"))
        axr.axhline(0, color="0.3", lw=0.5, zorder=2)

        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        # el eje lo fijan los bins: el nativo del azul es ruido y bajaria a 1e-3
        pos = ref.flux_bin[ref.flux_bin > 0] * k
        ax.set_ylim(0.12 * float(np.percentile(pos, 5)), 2.2 * float(np.max(pos)))
        ax.set_xlim(lo, hi)
        ax.tick_params(labelbottom=False)
        ax.set_title(obj.nombre, pad=3)
        axr.set_xlabel(r"Wavelength ($\mathrm{\AA}$, air)")
        if i == 0:
            ax.set_ylabel(r"$F_\lambda$ ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$)")
            axr.set_ylabel(r"(data $-$ model) / $\sigma$")
        ax.legend([p[0] for p in propias], [p[1] for p in propias], loc="lower right",
                  handlelength=1.3, fontsize=6.5, borderaxespad=0.3, labelspacing=0.2,
                  title="best template, binned GoF vs threshold", title_fontsize=6.5,
                  alignment="left")
    entradas["excluded from all fits"] = Patch(color="0.88", lw=0)
    entradas["excluded for X-shooter libraries only"] = Patch(facecolor="none", edgecolor="0.6",
                                                                hatch="////", lw=0)
    fig.legend(list(entradas.values()), list(entradas.keys()), loc="lower center",
               bbox_to_anchor=(0.5, 0.905), ncol=3, fontsize=6.5, handlelength=1.6,
               columnspacing=1.2, labelspacing=0.25)
    fig.savefig(out, pad_inches=0.04)
    plt.close(fig)


def companion_type(objetos, out: Path, xlim=(-1.0, 14.5)):
    """El tipo espectral por biblioteca: Delta-chi2 del ajuste NATIVO por subtipo.

    Una curva por biblioteca (el mejor espectro de cada subtipo), en el panel de
    cada objeto. Se marca el subtipo ganador y su intervalo (Delta-chi2 <= 1 con
    grados de libertad efectivos), y el borde de cobertura de cada biblioteca con
    un marcador hueco en su ultimo subtipo: un minimo EN el borde (`edge`) no
    acota el tipo por ese lado. No hay linea de aceptacion: el nativo mide el
    tipo y no tiene puerta absoluta; la bondad se juzga en bins de 25 A
    (`template_comparison`). El panel izquierdo de la version anterior (espectro
    + plantillas) se retira: lo sustituye `template_comparison`.
    """
    from musepipe.constants import spt_code as _codigo

    n = len(objetos)
    fig, axes = plt.subplots(1, n, figsize=(ANCHO_DOBLE_IN, 2.35), sharey=True, squeeze=False)
    axes = axes[0]
    for i, obj in enumerate(objetos):
        tf, _ = _g3_template_fit(obj)
        ax = axes[i]
        for j, (nombre, prueba) in enumerate(tf["library_tests"].items()):
            nt = prueba["native_type"]
            c = _color_bib(nombre, j)
            mk = MARCA_BIBLIOTECA.get(nombre, "o")
            pares = sorted((_codigo(s), float(v)) for s, v in nt["dchi2_by_spt"].items())
            x = np.array([p[0] for p in pares]); y = np.array([p[1] for p in pares])
            ax.plot(x, y, color=c, lw=0.8, marker=mk, ms=2.6, mew=0, zorder=3)
            # borde de cobertura: el ultimo (y primero, si cae dentro) subtipo
            for xb in {float(x.min()), float(x.max())}:
                if xlim[0] <= xb <= xlim[1]:
                    yb = float(y[np.argmin(np.abs(x - xb))])
                    ax.plot([xb], [yb], ls="none", marker=mk, ms=6.0, mfc="white", mec=c,
                            mew=0.9, zorder=4)
            xb = float(nt["spt_best_code"])
            iv = nt.get("spt_interval")
            if isinstance(iv, (list, tuple)) and len(iv) == 2:
                ax.plot([iv[0], iv[1]], [0, 0], color=c, lw=2.2, solid_capstyle="butt", zorder=5)
            ax.plot([xb], [0], ls="none", marker=mk, ms=5.0, color=c, mec="white", mew=0.5,
                    zorder=6)
            etq = f"{_nombre_bib(nombre)}: {nt['spt_best']}"
            if nt.get("edge"):
                etq += " (edge)"
            ax.plot([], [], color=c, marker=mk, ms=3.0, lw=0.8, label=etq)
        ax.set_yscale("symlog", linthresh=10.0, linscale=0.6)
        ax.set_ylim(-1.0, 1.5e5)
        ax.axhline(1.0, color="0.55", lw=0.5, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        ticks = [0, 2, 4, 6, 8, 10, 12, 14]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["M0", "M2", "M4", "M6", "M8", "L0", "L2", "L4"])
        ax.set_xlabel("Spectral type")
        ax.set_title(obj.nombre, pad=3)
        ax.plot([], [], ls="none", marker="o", ms=5, mfc="white", mec="0.3", mew=0.9,
                label="first/last subtype of a library")
        ax.plot([], [], color="0.55", lw=0.5, ls=":", label=r"$\Delta\chi^2 = 1$ (interval)")
        ax.legend(loc="lower left", handlelength=1.4, fontsize=6.5, labelspacing=0.25,
                  borderaxespad=0.3)
    axes[0].set_ylabel(r"$\Delta\chi^2$ (native sampling)")
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(out, pad_inches=0.04)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. hbeta_limit — la NO deteccion de Hbeta, y por que no acota la extincion
# --------------------------------------------------------------------------

def _linea_g2(obj: Objeto, nombre: str) -> dict:
    """La fila de `g2_line_measurements.csv` de una linea, o `{}` si no esta."""
    for fila in obj.filas("g2_line_measurements.csv"):
        if fila.get("name") == nombre:
            return fila
    return {}


def _gaussiana(wave, centro_A, flujo, fwhm_A):
    """Perfil gaussiano de flujo INTEGRADO `flujo` y anchura `fwhm_A`."""
    sigma = float(fwhm_A) / 2.3548200450309493
    return (flujo / (sigma * np.sqrt(2.0 * np.pi))
            * np.exp(-0.5 * ((wave - centro_A) / sigma) ** 2))


def hbeta_limit(objetos, out: Path, metodo="psffit", media_ventana_A=45.0):
    """Hbeta no detectada, con su limite superior y lo que el caso B predice.

    Existe porque la no deteccion de Hbeta es la que cierra la via del
    decremento de Balmer para medir la extincion, y un limite solo se puede
    juzgar viendo contra que ruido se midio. Tres cosas por panel:

    - el espectro calibrado de D2 y su `flux_err_total` (el mismo error que la
      figura de Halpha), en la ventana de Hbeta;
    - el limite superior de G2 dibujado como perfil, con la LSF **medida** de
      A4/M2 que declara el run, no una anchura inventada. Es el del 99 % del filtro
      adaptado si la tabla es de G2 v4 (`flux_upper_limit_99`), y el de 5 sigma si es
      anterior (el mismo criterio que `paper_cifras_extincion.py`);
    - donde caeria Hbeta si el decremento fuese el del caso B, escalando el
      Halpha MEDIDO de este mismo objeto. Solo se dibuja donde Halpha esta
      detectado, porque escalar un limite no ensena nada.

    Que ese perfil quede por debajo del ruido es el resultado: el limite de
    Hbeta no acota el decremento, y por tanto no acota A_V.
    """
    fig, axes = plt.subplots(1, len(objetos), figsize=(ANCHO_DOBLE_IN, 2.6))
    axes = np.atleast_1d(axes)

    for ax, obj in zip(axes, objetos):
        wave, flux, err, escala = _espectro(obj, metodo)
        cfg = obj.config
        lsf = float(cfg["h01_lsf_fwhm_A"])
        rv = float(cfg.get("h01_rv_sys_kms", 0.0))
        centro = HBETA_A * (1.0 + rv / 299792.458)

        sel = np.abs(wave - centro) <= media_ventana_A
        w = wave[sel]
        f = flux[sel] * escala * 1e18
        e = err[sel] * escala * 1e18
        ax.fill_between(w, f - e, f + e, color="0.6", alpha=0.30, lw=0,
                        label=r"$\pm1\sigma$")
        # el espectro va en gris oscuro y el rojo queda RESERVADO para lo que
        # el caso B predice: con los dos en el color del metodo, la prediccion
        # se confundia con el ruido del propio espectro.
        ax.plot(w, f, color="0.15", lw=0.8, label=NOMBRE_METODO[metodo])
        ax.axvline(centro, color="0.35", lw=0.5, ls=":")

        # nivel local del continuo, medido en la propia ventana y fuera de la
        # linea: dibujar los perfiles sobre cero mentiria sobre donde estan.
        fuera = np.abs(w - centro) > 3.0 * lsf
        base = float(np.nanmedian(f[fuera])) if np.any(fuera) else 0.0
        # los dos perfiles se dibujan SOLO alrededor de la linea: extendidos a
        # toda la ventana se leen como un continuo modelo, que no lo son.
        cerca = np.abs(w - centro) <= 6.0 * lsf

        hb = _linea_g2(obj, "Hbeta")
        lim99 = float(hb.get("flux_upper_limit_99") or "nan")
        if np.isfinite(lim99):
            lim, etiqueta = lim99, r"$99\%$ upper limit"
        else:
            lim, etiqueta = float(hb.get("flux_upper_limit_5sigma", "nan")), r"$5\sigma$ upper limit"
        if np.isfinite(lim) and lim > 0:
            perfil = base + _gaussiana(w[cerca], centro, lim * escala * 1e18, lsf)
            ax.plot(w[cerca], perfil, color="#1f77b4", lw=0.9, ls="--",
                    label=etiqueta)

        ha = _linea_g2(obj, "Halpha")
        if ha.get("status") == "detected" and np.isfinite(lim) and lim > 0:
            # el flujo de integracion directa: el de las cotas de A_V de
            # `scripts/paper_cifras_extincion.py`, y el mayor de los dos estimadores
            # (con el limite del 99 % de G2 v4, que es de filtro adaptado, el cociente
            # sale por el lado menos restrictivo). Hasta el 2026-10-12 era el del
            # ajuste gaussiano, un 5 % menor en ROXs 12 b.
            f_ha = float(ha["flux_direct"]) * _factor_linea(obj)[0]   # × el factor de la línea (MUSE_FACTOR_LINEA)
            esperado = f_ha / CASO_B_HA_HB
            perfil = base + _gaussiana(w[cerca], centro, esperado * escala * 1e18, lsf)
            ax.plot(w[cerca], perfil, color="#d62728", lw=1.0,
                    label=r"H$\alpha$/%.2f (case B)" % CASO_B_HA_HB)
            # el numero es el resultado: cuantas veces por encima de lo que
            # habria que ver esta el limite. Sin el, la figura solo ensena
            # que una curva roja es pequena.
            ax.annotate(r"limit $= %.1f\times$ the case-B line" % (lim / esperado),
                        xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
                        va="bottom", fontsize=6.5, color="0.25")

        ax.set_title(obj.nombre)
        ax.set_xlim(centro - media_ventana_A, centro + media_ventana_A)
        ax.set_xlabel(r"Wavelength ($\mathrm{\AA}$, barycentric)")
        ax.legend(loc="upper left", handlelength=1.6)

    axes[0].set_ylabel(r"$F_\lambda$ ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ "
                       r"$\mathrm{\AA}^{-1}$)")
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. control_ring — el anillo de controles, que es el argumento del halo
# --------------------------------------------------------------------------

def control_ring(objetos, out: Path, metodo="psffit", media_ventana_A=3.0):
    """Donde se mide y donde se mide el halo, con el estadistico de cada sitio.

    El argumento de que la señal no es halo de la primaria no se lee en una
    tabla: las 33 posiciones de control estan **al mismo radio** que el
    compañero, o sea dentro del mismo halo, y ninguna se le acerca. Esta figura
    lo enseña en el sitio y en numero.

    Izquierda: el canal de Halpha del cubo con el fondo local ya restado, que es
    donde vive la deteccion, con el compañero y las 33 posiciones coloreadas por
    su propio estadistico. Derecha: ese estadistico contra el azimut, con el del
    compañero como linea.

    Las posiciones se reconstruyen con la MISMA funcion que uso la extraccion
    (`same_radius_control_positions`) y los mismos knobs del run; los valores
    salen del npz de nulos de E1, en el mismo orden.
    """
    from astropy.io import fits

    from musepipe.apertures import same_radius_control_positions

    obj = objetos[0]
    q = obj.qc("stage01c_qc.json")
    sy, sx = map(float, q["primary"]["pos_yx"])
    cy, cx = map(float, q["companion"]["pos_yx"])
    pix = float(q["pixel_scale_arcsec"])
    cfg = obj.config
    h01 = obj.qc("stage_h01_qc.json")
    pico = float(h01["line"]["rest_A"])

    with fits.open(obj.etapa("cube_residual_local_object.fits"), memmap=True) as hdul:
        cubo = hdul[0].data
        nz, ny, nx = cubo.shape
        w0 = float(obj.qc("stage01_qc.json")["wavelength_info"]["wmin_A"])
        dw = float(obj.qc("stage01_qc.json")["wavelength_info"]["dw_A"])
        wave = w0 + dw * np.arange(nz)
        sel = np.abs(wave - pico) <= media_ventana_A
        img = np.nanmean(np.asarray(cubo[sel], dtype=np.float32), axis=0)

    pos = same_radius_control_positions(
        (cy, cx), (sy, sx), ny, nx,
        n_positions=int(cfg.get(f"x0{ {'aperture':1,'optimal_ls':2,'psffit':3}.get(metodo,3) }_control_apertures", 38)),
        exclude_angle_deg=float(cfg.get("x03_control_exclude_angle_deg", 25.0)))
    z = np.load(obj.etapa("stage_h01_null_maxima.npz"))[f"{metodo}_null_maxima"]
    if len(pos) != len(z):
        raise SystemExit(f"{len(pos)} posiciones contra {len(z)} nulos: la reconstruccion no cuadra")
    z_obj = max(float(r["matched_z"]) for r in obj.filas("halpha_detection_by_method.csv")
                if r["method"] == metodo)

    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_DOBLE_IN, 3.1),
                            gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.42})
    ax = axes[0]
    ext = [(-0.5 - sx) * pix, (nx - 0.5 - sx) * pix, (-0.5 - sy) * pix, (ny - 0.5 - sy) * pix]
    # el nucleo satura cualquier escala lineal; se corta en el percentil 99 del
    # ANILLO, que es la zona que la figura discute, no en el del campo entero.
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(yy - sy, xx - sx)
    anillo = np.isfinite(img) & (np.abs(rr - np.hypot(cy - sy, cx - sx)) < 12.0)
    v = np.nanpercentile(img[anillo], [3.0, 99.0])
    ax.imshow(img, origin="lower", extent=ext, cmap="Greys", vmin=v[0], vmax=v[1],
              interpolation="nearest")
    ang = np.linspace(0, 2 * np.pi, 361)
    r = float(np.hypot(cy - sy, cx - sx)) * pix
    ax.plot(r * np.cos(ang), r * np.sin(ang), color="0.55", lw=0.5, ls="--")
    puntos = ax.scatter([(p[1] - sx) * pix for p in pos], [(p[0] - sy) * pix for p in pos],
                        c=z, cmap="viridis", vmin=0.0, vmax=max(3.5, float(np.nanmax(z))),
                        s=16, edgecolors="k", linewidths=0.3, zorder=3)
    ax.plot((cx - sx) * pix, (cy - sy) * pix, marker="o", ms=7, mfc="none",
            mec="#d62728", mew=1.2, zorder=4)
    ax.annotate("b", ((cx - sx) * pix, (cy - sy) * pix), textcoords="offset points",
                xytext=(8, 4), color="#d62728", fontsize=8)
    ax.plot(0, 0, marker="+", color="k", ms=7, mew=1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("offset from primary (arcsec)")
    ax.set_ylabel("offset from primary (arcsec)")
    cb = fig.colorbar(puntos, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(r"control $z$", fontsize=7, labelpad=1)

    ax = axes[1]
    az = np.degrees(np.arctan2([p[0] - sy for p in pos], [p[1] - sx for p in pos])) % 360.0
    orden = np.argsort(az)
    ax.scatter(az[orden], z[orden], c=z[orden], cmap="viridis", vmin=0.0,
               vmax=max(3.5, float(np.nanmax(z))), s=16, edgecolors="k", linewidths=0.3)
    ax.axhline(z_obj, color="#d62728", lw=1.0)
    ax.annotate(f"companion, $z = {z_obj:.1f}$", xy=(0.02, z_obj), xycoords=("axes fraction", "data"),
                va="bottom", fontsize=7, color="#d62728")
    ax.axhline(float(np.nanmax(z)), color="0.5", lw=0.6, ls="--")
    ax.annotate(f"largest control, $z = {np.nanmax(z):.1f}$", xy=(0.02, float(np.nanmax(z))),
                xycoords=("axes fraction", "data"), va="bottom", fontsize=6.5, color="0.35")
    ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylim(0, z_obj * 1.18)
    ax.set_xlabel("azimuth around the primary (deg)")
    ax.set_ylabel(r"matched-filter $z$")
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. psf_radial — la primaria, los modelos y lo que sobra
# --------------------------------------------------------------------------

def _perfil_radial(img, cy, cx, r_max_px, *, excluir=None, paso_px=1.0):
    """Mediana azimutal en anillos de `paso_px`, excluyendo lo que se le diga."""
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(yy - cy, xx - cx)
    bueno = np.isfinite(img)
    if excluir is not None:
        for ey, ex, er in excluir:
            bueno &= np.hypot(yy - ey, xx - ex) > er
    bordes = np.arange(0.0, r_max_px + paso_px, paso_px)
    r, v = [], []
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = bueno & (rr >= lo) & (rr < hi)
        if m.sum() >= 6:
            r.append(0.5 * (lo + hi)); v.append(float(np.nanmedian(img[m])))
    return np.asarray(r), np.asarray(v)


def psf_radial(objetos, out: Path, wave_A=None, media_ventana_A=10.0):
    """Perfil radial de la primaria contra los modelos de PSF, y el residuo.

    Es la otra mitad del argumento del halo: el compañero se mide sobre un
    fondo que este modelo tiene que reproducir, y hasta donde no lo reproduce
    es el sistematico que el paper arrastra. Se dibujan los DOS modelos que C1
    deja en disco --la mezcla por exposicion, que es la que usa la cadena, y el
    psfao ajustado sobre el cubo combinado-- porque la diferencia entre ellos es
    del tamaño del efecto.

    Los modelos se normalizan dentro de `norm_radius_px` por construccion, asi
    que se escalan al dato por su flujo dentro de ese mismo radio: no hay ningun
    grado de libertad ajustado aqui.
    """
    from astropy.io import fits

    from musepipe.psf import evaluate_psf_model

    obj = objetos[0]
    q = obj.qc("stage01c_qc.json")
    sy, sx = map(float, q["primary"]["pos_yx"])
    cy, cx = map(float, q["companion"]["pos_yx"])
    pix = float(q["pixel_scale_arcsec"])
    r_comp = float(np.hypot(cy - sy, cx - sx))
    lam = float(wave_A if wave_A is not None else obj.qc("stage_h01_qc.json")["line"]["rest_A"])

    with fits.open(obj.etapa("stage01_cropped_cube_stack.fits")) as hdul:
        wave = np.asarray(hdul["WAVELENGTH"].data, dtype=float)
        sel = np.abs(wave - lam) <= media_ventana_A
        img = np.nanmedian(np.asarray(hdul["CUBES"].data[0][sel], dtype=np.float32), axis=0)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(yy - sy, xx - sx)
    fondo = float(np.nanmedian(img[np.isfinite(img) & (rr > 0.92 * min(sy, sx, ny - sy, nx - sx))]))
    img = img - fondo

    # el ultimo 8 % del radio son esquinas con pocos pixeles: el perfil ahi es
    # borde de campo, no halo, y arrastraba el residuo a -50 %.
    r_max = 0.92 * float(min(sy, sx, ny - 1 - sy, nx - 1 - sx))
    r_dat, v_dat = _perfil_radial(img, sy, sx, r_max, excluir=[(cy, cx, 10.0)])

    modelos = [("per-observation mixture", "psf_model.json", "#d62728"),
               ("combined-cube fit", "psf_model_combined.json", "#1f77b4")]
    dentro = np.isfinite(img) & (rr <= 25.0)
    flujo_dato = float(np.nansum(img[dentro]))

    fig, axes = plt.subplots(2, 1, figsize=(ANCHO_COL_IN * 1.65, 4.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.08})
    axes[0].plot(r_dat * pix, v_dat, color="0.10", lw=1.0, label=f"{obj.nombre.rsplit(' ', 1)[0]} A, data")
    for etq, fichero, color in modelos:
        try:
            doc = json.loads(obj.etapa(fichero).read_text())
        except SystemExit:
            continue
        mod = evaluate_psf_model(doc, lam, yy - sy, xx - sx) * flujo_dato
        r_m, v_m = _perfil_radial(mod, sy, sx, r_max)
        axes[0].plot(r_m * pix, v_m, color=color, lw=1.6 if "mixture" in etq else 0.9,
                     ls="--", alpha=0.85 if "mixture" in etq else 1.0, label=etq)
        # residuo fraccional sobre el perfil comun
        v_i = np.interp(r_dat, r_m, v_m)
        axes[1].plot(r_dat * pix, 100.0 * (v_dat - v_i) / np.abs(v_dat), color=color,
                     lw=1.6 if "mixture" in etq else 0.9,
                     alpha=0.85 if "mixture" in etq else 1.0)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("azimuthal median (arbitrary units)")
    axes[0].legend(loc="upper right", handlelength=1.6)
    axes[1].axhline(0.0, color="0.5", lw=0.6)
    axes[1].axhspan(-5.0, 5.0, color="0.88", lw=0, zorder=0)
    axes[1].set_ylim(-60, 60)
    axes[1].set_ylabel("residual (%)")
    axes[1].set_xlabel("radius from primary (arcsec)")
    for ax in axes:
        ax.axvline(r_comp * pix, color="#2ca02c", lw=0.8, ls=":")
    axes[0].annotate("companion", xy=(r_comp * pix, 0.06), xycoords=("data", "axes fraction"),
                     rotation=90, va="bottom", ha="right", fontsize=6.5, color="#2ca02c")
    axes[1].set_xlim(0.0, r_max * pix)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. null_distributions — el estadistico contra su nula
# --------------------------------------------------------------------------

def null_distributions(objetos, out: Path, metodo="psffit"):
    """Nula empirica de los controles, la Gumbel ajustada y el valor medido.

    La Gumbel es la que E1 usa para la FAP parametrica: se dibuja con los
    `loc`/`scale` guardados en el QC, no re-ajustados aqui.
    """
    fig, axes = plt.subplots(len(objetos), 1, figsize=(ANCHO_COL_IN, 3.6),
                             sharex=False)
    axes = np.atleast_1d(axes)

    for i, (ax, obj) in enumerate(zip(axes, objetos)):
        nulos = np.load(obj.etapa("stage_h01_null_maxima.npz"))[f"{metodo}_null_maxima"]
        qc = obj.qc("stage_h01_qc.json")
        par = qc["parametric_fap"]["by_method"][metodo]
        fila = next(r for r in obj.filas("halpha_detection_by_method.csv")
                    if r["method"] == metodo)
        z = float(fila["matched_z"])

        ax.hist(nulos, bins=12, color=_color(i), alpha=0.35,
                density=True, label=f"controls ($n={len(nulos)}$)")
        loc, scale = float(par["loc"]), float(par["scale"])
        x = np.linspace(min(nulos.min(), 0.0), max(nulos.max(), z) * 1.08, 400)
        u = (x - loc) / scale
        ax.plot(x, np.exp(-(u + np.exp(-u))) / scale, color="0.25", lw=0.9,
                label=f"Gumbel fit ($p_{{\\rm KS}}={par['ks_p']:.2f}$)")
        ax.axvline(z, color=_color(i), lw=1.3)
        # abajo y a la izquierda de la linea: arriba a la derecha esta la leyenda
        ax.annotate(f"companion\n$z={z:.1f}$", (z, ax.get_ylim()[1] * 0.16),
                    textcoords="offset points", xytext=(-4, 0), ha="right",
                    va="center", fontsize=6.5, color=_color(i))
        ax.set_title(f"{obj.nombre} — {NOMBRE_METODO[metodo]}", loc="left")
        ax.set_ylabel("density")
        ax.legend(loc="upper right", handlelength=1.3)

    axes[-1].set_xlabel(r"matched-filter statistic $z$")
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. injection_throughput — recuperacion contra flujo inyectado
# --------------------------------------------------------------------------

def injection_throughput(objetos, out: Path):
    """Throughput de E4 contra el flujo de linea inyectado, por metodo.

    Solo `variant == nominal` y `continuum_mode == none`: las variantes de PSF
    +/-10 % son el sistematico, no la curva, y el modo `flat` no existe en los
    dos objetos, asi que mezclarlo compararia poblaciones distintas.
    """
    fig, axes = plt.subplots(len(objetos), 1, figsize=(ANCHO_COL_IN, 3.9),
                             sharex=False)
    axes = np.atleast_1d(axes)

    for ax, obj in zip(axes, objetos):
        filas = [r for r in obj.filas("injection_throughput_by_method.csv")
                 if r["variant"] == "nominal" and r["continuum_mode"] == "none"
                 and float(r["injected_flux"]) > 0]
        qc = obj.qc("stage_h04_qc.json")
        meseta = qc["throughput"]["per_method_at_snr5"]

        for metodo in COLOR_METODO:
            sub = [r for r in filas if r["method"] == metodo]
            if not sub:
                continue
            porf: dict[float, list[float]] = {}
            for r in sub:
                v = float(r["throughput"])
                if math.isfinite(v):
                    porf.setdefault(float(r["injected_flux"]), []).append(v)
            xs = sorted(porf)
            med = np.array([np.median(porf[x]) for x in xs])
            err = np.array([np.std(porf[x], ddof=1) / math.sqrt(len(porf[x]))
                            if len(porf[x]) > 1 else 0.0 for x in xs])
            ax.errorbar(xs, med, yerr=err, color=COLOR_METODO[metodo], lw=0.8,
                        marker="o", ms=2.0, capsize=1.2, elinewidth=0.6,
                        label=NOMBRE_METODO[metodo])
            if metodo in meseta:
                ax.axhline(meseta[metodo]["throughput"], color=COLOR_METODO[metodo],
                           lw=0.5, ls=":", alpha=0.7)

        ax.axhline(1.0, color="0.5", lw=0.5, ls="--")
        ax.set_xscale("log")
        ax.set_title(obj.nombre, loc="left")
        ax.set_ylabel("throughput")
        ax.set_xlabel(r"injected line flux ($10^{-20}$ erg s$^{-1}$ cm$^{-2}$)")

    axes[0].legend(ncol=2, loc="lower right", handlelength=1.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. mdot_mass_plane — las dos restricciones en el plano Mdot-masa
# --------------------------------------------------------------------------

def _factor_linea(obj) -> tuple[float, float]:
    """Noche mala de ROXs 12 b (2026-12-02): el factor de la línea detectada (`MUSE_FACTOR_LINEA`, 1.0 sin ella) y la
    pendiente a de la relación L_acc–L_Hα del run: el flujo × f, L_acc y Mdot × f^a.

    El factor se declara por run (`suelo_cromosferico.factor_linea`). Sin factor para el run del objeto devuelve
    (1.0, 1.0) sin leer la pendiente de la config, y las figuras quedan como sin la variable, bit a bit."""
    from scripts import suelo_cromosferico as sc
    run = getattr(obj, "run_id", None)
    f = sc.factor_linea(run) if run else 1.0
    if f == 1.0:
        return 1.0, 1.0
    return f, float(obj.config["h03_lacc_lha_a"])


def _mdot_de_este_trabajo(obj: Objeto) -> dict:
    """La medida o el limite de Mdot del objeto, leidos de G3/E3."""
    cfg = obj.config
    masa_mjup = float(cfg["h03_companion_mass_msun"]) * MSUN_A_MJUP
    g3 = obj.qc("stage_g3_qc.json")
    mdot = g3.get("mdot_p50_msun_yr")
    # El error asimetrico sale de la fila `mdot` de la tabla de G3, que es
    # el percentil del MC; el QC solo publica la mediana.
    fila = next((r for r in obj.filas("g3_physical_properties.csv")
                 if r["property"] == "mdot"), None)
    # Un Mdot de G3 sacado de una L_acc que es cota es cota: se dibuja el limite de E3.
    es_cota = "upper_limit" in (g3.get("mdot_label"), (fila or {}).get("label"))
    veredicto = (obj.qc("stage_h01_qc.json").get("verdict") or {}).get("verdict")
    if veredicto == "detection" and (mdot is None or es_cota):
        # Asi fallaba en silencio desde el 2026-09-24: G3 dejo de publicar el Mdot en su
        # QC final y la deteccion de ROXs 12 b se dibujaba como el limite de E3.
        raise SystemExit(f"{obj.nombre}: E1 dice `detection` pero G3 no publica un Mdot medido "
                         f"(mdot_p50={mdot}, etiqueta={g3.get('mdot_label') or (fila or {}).get('label')})")
    if mdot is not None and not es_cota:
        lo = hi = None
        if fila:
            lo = _o_nan(fila["err_stat_lo"])
            hi = _o_nan(fila["err_stat_hi"])
        f, a = _factor_linea(obj)            # la corrección de la noche mala (1.0 sin la variable)
        k = f ** a
        return {"masa_mjup": masa_mjup, "mdot": float(mdot) * k, "limite": False,
                "lo": None if lo is None else lo * k, "hi": None if hi is None else hi * k}

    # Sin medida: el limite superior de E3 en el metodo canonico de D2, en la
    # fila `method` (no `combined_final`, que agrega los seis). Se cita la
    # relacion de Alcala+17, la misma que G3 usa para la deteccion; la de
    # Aoyama+21 viaja en `mdot_aoyama21_msun_yr` y da ~x20 mas.
    canonico = obj.qc("stage_x11_qc.json")["canonical_method"]
    fila = next(r for r in obj.filas("halpha_upper_limits.csv")
                if r["row_kind"] == "method" and r["method"] == canonico)
    return {"masa_mjup": masa_mjup, "mdot": float(fila["mdot_msun_yr"]),
            "limite": True, "lo": None, "hi": None}


def mdot_mass_plane(objetos, out: Path, literatura: Path | None = None):
    """Las dos restricciones homogeneas, sobre la compilacion de literatura.

    La literatura NO se inventa: la genera `scripts/build_literature_mdot.py`
    desde CASPAR (Betti+23), y aqui solo se dibuja. Se separan las
    determinaciones hechas con la MISMA relacion que este trabajo (Alcala+17)
    de las demas: es la unica comparacion homogenea, y la dispersion vertical
    de un mismo objeto entre relaciones es lo que el pie afirma.
    """
    fig, ax = plt.subplots(figsize=(ANCHO_COL_IN, 2.9))

    if literatura is not None and literatura.exists():
        with open(literatura, newline="") as fh:
            # el CSV lleva la procedencia de cada cifra en cabecera comentada
            lit = list(csv.DictReader(l for l in fh if not l.lstrip().startswith("#")))

        def _es_limite(r):
            return str(r.get("is_limit", "")).strip().lower() in ("1", "true", "yes")

        def _misma_relacion(r):
            # el CSV trae el nombre con acento grave, tal cual lo escribe CASPAR
            return "alcal" in str(r.get("relation", "")).lower()

        grupos = [
            ("same relation (Alcal\u00e1+17)", _misma_relacion, "#4c72b0", 0.85),
            ("other relations", lambda r: not _misma_relacion(r), "0.62", 0.8),
        ]
        for etiqueta, prueba, color, alfa in grupos:
            med = [(float(r["mass_mjup"]), float(r["mdot_msun_yr"]))
                   for r in lit if prueba(r) and not _es_limite(r)]
            lim = [(float(r["mass_mjup"]), float(r["mdot_msun_yr"]))
                   for r in lit if prueba(r) and _es_limite(r)]
            if med:
                ax.plot(*zip(*med), ls="none", marker="o", ms=3.2, mfc=color,
                        mec="0.25", mew=0.4, alpha=alfa, label=f"lit., {etiqueta}")
            if lim:
                xs, ys = zip(*lim)
                ax.errorbar(xs, ys, yerr=[np.array(ys) * 0.5, np.zeros(len(ys))],
                            ls="none", marker="v", ms=3.2, color=color,
                            mec="0.25", mew=0.4, elinewidth=0.5, capsize=0,
                            uplims=True, alpha=alfa,
                            label=f"lit. upper lim., {etiqueta}")
    else:
        print(f"AVISO: sin compilacion de literatura ({literatura}); la figura "
              "sale solo con las dos restricciones de este trabajo.", file=sys.stderr)

    for i, obj in enumerate(objetos):
        d = _mdot_de_este_trabajo(obj)
        c = _color(i)
        if d["limite"]:
            ax.errorbar([d["masa_mjup"]], [d["mdot"]],
                        yerr=[[d["mdot"] * 0.6], [0.0]], uplims=True,
                        ls="none", marker="v", ms=5.0, color=c, mfc=c,
                        elinewidth=0.9, capsize=0,
                        label=f"{obj.nombre} (this work, upper limit)")
        else:
            # barra vertical = percentiles del MC de G3; el 0.3 dex de dispersion
            # de la relacion de Alcala+17 ya va dentro de ese MC.
            yerr = None
            if d["lo"] and d["hi"] and math.isfinite(d["lo"]) and math.isfinite(d["hi"]):
                yerr = [[d["mdot"] - d["lo"]], [d["hi"] - d["mdot"]]]
            ax.errorbar([d["masa_mjup"]], [d["mdot"]], yerr=yerr, ls="none",
                        marker="*", ms=9.0, color=c, mec="k", mew=0.4,
                        elinewidth=0.9, capsize=1.5,
                        label=f"{obj.nombre} (this work)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    # Con solo dos puntos el rango automatico los pega a las esquinas; y en log
    # las etiquetas de masa salen como 1.2x10^1. Se fijan a mano.
    ax.set_xlim(4.0, 45.0)
    ax.set_xticks([5, 10, 20, 40])
    ax.set_xticklabels(["5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_xlabel(r"companion mass ($M_{\rm Jup}$)")
    ax.set_ylabel(r"$\dot{M}$ ($M_\odot$ yr$^{-1}$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2,
              handlelength=1.2, columnspacing=1.0, fontsize=5.8)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. contrast_curves — sensibilidad de linea en todo el campo
# --------------------------------------------------------------------------

def contrast_curves(objetos, out: Path):
    """Curvas de contraste de linea a 5 sigma, con la banda 25--75 %.

    Un panel por objeto y una curva por metodo de sustraccion de halo: son los
    unicos que E5 corre en rejilla de anillo.
    """
    fig, axes = plt.subplots(len(objetos), 1, figsize=(ANCHO_COL_IN, 3.9))
    axes = np.atleast_1d(axes)

    for ax, obj in zip(axes, objetos):
        qc = obj.qc("stage_h05_qc.json")
        pix = float(obj.qc("stage01c_qc.json")["pixel_scale_arcsec"])
        umbral = float(qc["params"]["threshold_sigma"])
        filas = obj.filas("contrast_curve_by_method.csv")
        sep_comp = _separacion_arcsec(obj)

        for metodo in sorted({r["method"] for r in filas}):
            sub = sorted((r for r in filas if r["method"] == metodo),
                         key=lambda r: float(r["separation_px"]))
            sep = np.array([float(r["separation_px"]) for r in sub]) * pix
            # una celda vacia es "no alcanzado con ningun contraste de la
            # rejilla" — se deja como hueco, no se rellena con el vecino.
            c50, c25, c75 = (np.array([_o_nan(r[k]) for r in sub])
                             for k in ("contrast_50", "contrast_25", "contrast_75"))
            col = COLOR_METODO.get(metodo, "0.4")
            ax.fill_between(sep, c25, c75, color=col, alpha=0.20, lw=0)
            # Con marcador: la curva es escalonada porque el contraste inyectado
            # es una rejilla de 9 valores log-espaciados, no un barrido continuo.
            # Dibujarla lisa fingiria una resolucion que la medida no tiene.
            ax.plot(sep, c50, color=col, lw=0.9, marker="o", ms=2.0,
                    label=NOMBRE_METODO.get(metodo, metodo))

        ax.axvline(sep_comp, color="0.35", lw=0.6, ls="--")
        ax.annotate("companion", (sep_comp, ax.get_ylim()[1]), rotation=90,
                    textcoords="offset points", xytext=(3, -22), fontsize=6,
                    color="0.35", va="top")
        ax.set_yscale("log")
        ax.set_title(f"{obj.nombre} — {umbral:.0f}$\\sigma$ line contrast", loc="left")
        ax.set_ylabel("line contrast")
        ax.set_xlabel("separation (arcsec)")
        ax.legend(loc="upper right", handlelength=1.3)

    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def _o_nan(texto) -> float:
    """Celda de CSV a float; la vacia es NaN, no cero."""
    return float(texto) if str(texto).strip() else float("nan")


def _separacion_arcsec(obj: Objeto) -> float:
    qc = obj.qc("stage01c_qc.json")
    py, px = qc["primary"]["pos_yx"]
    cy, cx = qc["companion"]["pos_yx"]
    return math.hypot(cy - py, cx - px) * float(qc["pixel_scale_arcsec"])


# --------------------------------------------------------------------------
# Fig. psf_chromatic — el modelo de PSF contra la longitud de onda
# --------------------------------------------------------------------------

def _csv_float(path: Path, columnas):
    with open(path, newline="") as fh:
        filas = list(csv.DictReader(fh))
    salida = {}
    for c in columnas:
        salida[c] = np.array([float(r[c]) if r.get(c) not in ("", None) else np.nan
                              for r in filas])
    return salida, filas


def _mediana_movil(y, ventana: int):
    """Mediana movil centrada, con los bordes acortados en vez de rellenados."""
    y = np.asarray(y, dtype=float)
    media = np.empty_like(y)
    h = ventana // 2
    for i in range(y.size):
        media[i] = np.nanmedian(y[max(0, i - h):min(y.size, i + h + 1)])
    return media


def psf_chromatic(objetos, out: Path):
    """Los dos ajustes de C1 contra lambda: FWHM de Moffat y r0 de psfao.

    C1 ajusta siempre las dos formas y se queda con la de menor residuo de
    anillo; el panel de abajo dibuja ese residuo, que es el criterio. La linea
    de trazos en r0 es la ley de Fried (r0 propto lambda^{6/5}) normalizada en
    el bin central, no un ajuste.
    """
    fig, axes = plt.subplots(3, 1, figsize=(ANCHO_COL_IN, 4.7), sharex=True)

    for i, obj in enumerate(objetos):
        col = _color(i)
        moffat, _ = _csv_float(obj.etapa("stage_e01_psf_params.csv"),
                               ["wave_center_A", "fwhm_maj", "fwhm_min",
                                "ring_residual_pct"])
        psfao, _ = _csv_float(obj.etapa("stage_e01_psfao_params.csv"),
                              ["lambda_A", "r0", "ring_residual_pct"])
        pix = float(obj.qc("stage01c_qc.json")["pixel_scale_arcsec"])
        forma = obj.qc("stage_e01_qc.json").get("psf_form", "")

        # Moffat: puntos sueltos y una mediana movil. Unirlos con linea fingiria
        # una tendencia cromatica que no hay — la dispersion bin a bin es la
        # degeneracion alpha-beta del ajuste, no seeing que cambie 0.15" entre
        # bins contiguos.
        w_m = moffat["wave_center_A"]
        fwhm = 0.5 * (moffat["fwhm_maj"] + moffat["fwhm_min"]) * pix
        axes[0].plot(w_m, fwhm, ls="none", color=col, marker="o", ms=1.8,
                     alpha=0.55, label=obj.nombre)
        axes[0].plot(w_m, _mediana_movil(fwhm, 7), color=col, lw=1.1)

        w_p, r0 = psfao["lambda_A"], psfao["r0"]
        ok = np.isfinite(r0)
        axes[1].plot(w_p[ok], r0[ok], color=col, lw=0.9, marker="o", ms=1.8,
                     label=obj.nombre)
        if ok.sum() > 2:
            j = int(np.flatnonzero(ok)[ok.sum() // 2])
            fried = r0[j] * (w_p / w_p[j]) ** 1.2
            axes[1].plot(w_p, fried, color="0.15", lw=0.7, ls=(0, (4, 2)),
                         alpha=0.9, zorder=3.5)

        axes[2].plot(w_m, moffat["ring_residual_pct"], color=col, lw=0.9, ls=":",
                     label=f"{obj.nombre} — Moffat")
        axes[2].plot(w_p, psfao["ring_residual_pct"], color=col, lw=0.9,
                     label=f"{obj.nombre} — AO ({forma})" if forma
                           else f"{obj.nombre} — AO")

    axes[0].set_ylabel("Moffat FWHM (arcsec)")
    axes[1].set_ylabel(r"$r_0$ (m)")
    axes[2].set_ylabel("ring residual (%)")
    axes[2].set_xlabel(r"Wavelength ($\mathrm{\AA}$)")
    axes[0].legend(loc="upper right", handlelength=1.3)
    axes[1].legend(handles=[*axes[1].get_legend_handles_labels()[0],
                            Line2D([], [], color="0.15", lw=0.7, ls=(0, (4, 2)))],
                   labels=[*axes[1].get_legend_handles_labels()[1],
                           r"Fried, $r_0\propto\lambda^{6/5}$"],
                   loc="upper left", handlelength=1.6)
    axes[2].legend(loc="upper right", ncol=1, handlelength=1.3)
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. extinction — lo que cuesta la extincion, y que afirmacion le sobrevive
# --------------------------------------------------------------------------

def _cadena_mdot(phys, f_obs_cgs, av):
    """`(l_halpha_lsun, l_acc_lsun, mdot)` a un A_V dado, con la cadena publicada.

    Es LA de las etapas -- `stage_h03_limits` mas el factor magnetosferico de
    `R_in = 5R` -- no una reimplementacion: si esa cadena cambia, esta figura
    cambia con ella o falla su anclaje.
    """
    from musepipe.stages.stage_h03_limits import (L_SUN_ERG_S, MAGNETOSPHERIC_FACTOR,
                                                  lacc_lsun_from_lha, luminosity_erg_s,
                                                  mdot_msun_yr_from_lacc)
    f_dered = f_obs_cgs * 10.0 ** (0.4 * av * phys["a_halpha_over_av"])
    lha = luminosity_erg_s(f_dered, phys["distance_pc"]) / L_SUN_ERG_S
    lacc = lacc_lsun_from_lha(lha, phys["lacc_lha_a"], phys["lacc_lha_b"])
    mdot = MAGNETOSPHERIC_FACTOR * mdot_msun_yr_from_lacc(
        lacc, phys["companion_mass_msun"], phys["companion_radius_rsun"])
    return lha, lacc, mdot


def flujo_halpha_de_g3(obj: Objeto, linea: dict) -> tuple[float, str]:
    """El flujo de Halpha con el que G3 calcula L_acc en una deteccion (unidad de G2) y su fuente.

    Lo dice el QC de G3 (`halpha_flux_source`): desde el 2026-11-20 (decision del autor,
    auditoria T1) el ajuste gaussiano de G2 (`flux_fit`); antes, y si G2 no trae ajuste, la
    integracion directa (`flux_direct`). Se lee del QC y no se supone, para que la curva de Mdot
    caiga sobre el numero publicado con cualquier G3; sin la clave en el QC, la regla de G3.
    Hasta el 2026-11-22 este script leia siempre `flux_direct` (lectura de la re-corrida, §5.3).
    """
    declarado = str((obj.qc("stage_g3_qc.json") or {}).get("halpha_flux_source") or "")
    try:
        ajuste = float(linea.get("flux_fit", "nan"))
    except (TypeError, ValueError):
        ajuste = float("nan")
    if declarado.startswith("G2 Gaussian fit"):
        return float(linea["flux_fit"]), "G2 flux_fit (Gaussian fit, the flux of G3)"
    if declarado.startswith("G2 direct integration"):
        return float(linea["flux_direct"]), "G2 flux_direct (direct integration, the flux of this G3)"
    if declarado:
        raise SystemExit(f"{obj.nombre}: G3 declara una fuente de Halpha que no es de G2: {declarado!r}")
    if np.isfinite(ajuste) and ajuste > 0:
        return ajuste, "G2 flux_fit (Gaussian fit; G3 QC without halpha_flux_source)"
    return float(linea["flux_direct"]), "G2 flux_direct (no fit; G3 QC without halpha_flux_source)"


def _entrada_extincion(obj: Objeto) -> dict:
    """Flujo observado y Mdot publicado del objeto, con su naturaleza.

    Deteccion: el flujo que consume G3 (`flujo_halpha_de_g3`: el ajuste gaussiano de
    G2 desde el 2026-11-20) y su `mdot_p50_msun_yr`, que es la MEDIANA del Monte Carlo
    -- por eso el anclaje le da holgura y al limite no.
    Limite: el `f_lim_observed` de E3 en el metodo canonico y su `mdot`, que es
    valor puntual y tiene que caer exacto.
    """
    from musepipe.stages.stage_h03_limits import physical_inputs_from_config

    cfg = obj.config
    phys = physical_inputs_from_config(dict(cfg))
    escala = float(cfg["h03_flux_unit_cgs"])
    h03 = obj.qc("stage_h03_qc.json")
    canonico = h03["canonical_method"]
    # Deteccion o limite lo decide la MISMA regla que la figura Mdot-masa. Antes
    # bastaba con que G3 publicara `mdot_p50_msun_yr`, y desde el 2026-09-26 G3
    # lo publica tambien para ROXs 42B b, con etiqueta `upper_limit` (su propio
    # limite de G2, no el de E3): la figura trataba el limite como deteccion y
    # su anclaje fallaba, asi que no se podia regenerar.
    propio = _mdot_de_este_trabajo(obj)
    if not propio["limite"]:
        mdot_pub = propio["mdot"]
        # DOS flujos, a proposito. `f_obs` es el que consume G3 (el que declara
        # su QC) y es el unico con el que la curva de Mdot cae sobre el numero
        # publicado. `f_mf` es el del filtro adaptado de E1, que es el
        # estimador con el que se mide el LIMITE del otro objeto: comparar
        # contrastes exige el mismo estimador en los dos lados.
        linea = next(r for r in obj.filas("g2_line_measurements.csv") if r["name"] == "Halpha")
        det = next(r for r in obj.filas("halpha_detection_by_method.csv")
                   if r["method"] == canonico)
        f_g3, fuente = flujo_halpha_de_g3(obj, linea)
        f, _a = _factor_linea(obj)           # noche mala de ROXs 12 b: el flujo de la línea × f (mdot_pub ya lleva f^a)
        return {"phys": phys, "f_obs": f_g3 * escala * f, "f_obs_fuente": fuente,
                "f_mf": float(det["matched_flux"]) * escala * f,
                "mdot_pub": float(mdot_pub), "limite": False, "tol": 0.05}
    fila = next(L for L in h03["limits"] if L["method"] == canonico)
    f_lim = float(fila["f_lim_observed"])
    return {"phys": phys, "f_obs": f_lim, "f_obs_fuente": "E3 f_lim_observed (99 %, canonical method)",
            "f_mf": f_lim, "mdot_pub": float(fila["mdot"]), "limite": True, "tol": 1e-6}


def extinction(objetos, out: Path, av_max=6.0, dav_max=3.0):
    """Que cuesta la extincion supuesta, y que afirmacion del par le sobrevive.

    La extincion es la segunda palanca del Mdot y NADA de estos datos la mide: se
    adopta la de la primaria en los dos objetos. El paper lo dice en prosa y con
    una ecuacion de sensibilidad; esta figura lo pone en numeros dibujados.

    *Izquierda:* Mdot contra el A_V supuesto -- la deteccion de uno y el limite
    del otro -- por la MISMA cadena que publican las etapas. A su A_V adoptado
    cada curva tiene que caer sobre el numero publicado: se comprueba, y si no
    cae la figura **falla** en vez de dibujar una curva que discrepe de la tabla.

    *Derecha:* el contraste del par contra la extincion DIFERENCIAL -- la que
    tendria el segundo compañero de mas -- que es la cantidad que nadie ha
    medido. Van las dos afirmaciones: la de Mdot, que cruza cero pronto, y la de
    flujo de linea observado, que es un cociente de medidas y no depende de
    ningun A_V, por eso es plana. Entre las dos esta el argumento de la seccion
    de sistematicos: cual de las dos se sostiene sin medir la extincion.
    """
    if len(objetos) != 2:
        raise SystemExit("la figura de extincion compara DOS objetos; hay "
                         f"{len(objetos)} declarados con `paper`")

    datos = [_entrada_extincion(o) for o in objetos]
    for obj, d in zip(objetos, datos):
        av = d["phys"]["av"]
        mdot = _cadena_mdot(d["phys"], d["f_obs"], av)[2]
        desvio = abs(mdot / d["mdot_pub"] - 1.0)
        if desvio > d["tol"]:
            raise SystemExit(
                f"{obj.nombre}: la cadena da Mdot={mdot:.4e} a A_V={av:g} y el "
                f"producto publica {d['mdot_pub']:.4e} ({100 * desvio:.1f}% de "
                "desvio). La figura no se dibuja: discreparia de la tabla.")

    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_DOBLE_IN, 2.6))

    # -- izquierda: Mdot contra el A_V supuesto ---------------------------
    ax = axes[0]
    rejilla = np.linspace(0.0, av_max, 121)
    for i, (obj, d) in enumerate(zip(objetos, datos)):
        color = _color(i)
        curva = np.array([_cadena_mdot(d["phys"], d["f_obs"], a)[2] for a in rejilla])
        etq = f"{obj.nombre} " + ("(99% limit)" if d["limite"] else "(detection)")
        ax.plot(rejilla, curva, color=color, lw=1.1,
                ls="--" if d["limite"] else "-", label=etq)
        av, av_err = d["phys"]["av"], d["phys"]["av_err"]
        ax.axvspan(av - av_err, av + av_err, color=color, alpha=0.10, lw=0)
        ax.plot([av], [d["mdot_pub"]], marker="v" if d["limite"] else "o",
                ms=4.0, color=color, zorder=5)
        ax.annotate(f"$A_V={av:g}$", (av, d["mdot_pub"]), textcoords="offset points",
                    xytext=(5, -10 if d["limite"] else 5), fontsize=6.5, color=color)
    phys = datos[0]["phys"]
    pend = 0.4 * phys["lacc_lha_a"] * phys["a_halpha_over_av"]
    ax.set_yscale("log")
    ax.set_xlim(0.0, av_max)
    ax.set_xlabel(r"assumed $A_V$ (mag)")
    ax.set_ylabel(r"$\dot{M}_{\rm acc}$ ($M_\odot$ yr$^{-1}$)")
    ax.legend(loc="upper left", handlelength=1.6,
              title=(r"slope $0.4\,a\,A_{\mathrm{H}\alpha}/A_V$ = "
                     f"{pend:.3f}" r" dex mag$^{-1}$"),
              title_fontsize=6.5)

    # -- derecha: el contraste contra la extincion DIFERENCIAL -------------
    ax = axes[1]
    dav = np.linspace(0.0, dav_max, 121)
    a, b = datos  # el orden lo fija `paper.order` en targets/
    # El contraste de Mdot usa el MISMO estimador en los dos lados: el filtro
    # adaptado, que es en el que se mide el limite del otro objeto. Hasta el
    # 2026-10-12 la deteccion entraba con el Mdot de la Tabla 5, que sale de la
    # integracion directa (26 % mas flujo en ROXs 12 b), y el contraste mezclaba
    # estimadores aunque el pie de la tabla decia lo contrario. Los dos lados van
    # por la cadena de las etapas (`_cadena_mdot`), sin el Monte Carlo de G3.
    mdot_a = _cadena_mdot(a["phys"], a["f_mf"], a["phys"]["av"])[2]
    mdot_b = np.array([_cadena_mdot(b["phys"], b["f_mf"], b["phys"]["av"] + x)[2] for x in dav])
    contraste_mdot = np.log10(mdot_a / mdot_b)
    contraste_flujo = math.log10(a["f_mf"] / b["f_mf"])

    ax.plot(dav, contraste_mdot, color="#d62728", lw=1.1,
            label=r"$\Delta\log\dot{M}_{\rm acc}$ (matched filter on both)")
    ax.axhline(contraste_flujo, color="0.20", lw=1.1, ls="-.",
               label=r"$\Delta\log F(\mathrm{H}\alpha)$, observed")
    ax.axhline(0.0, color="0.5", lw=0.6, ls=":")
    cruce = float(np.interp(0.0, contraste_mdot[::-1], dav[::-1]))
    if 0.0 < cruce < dav_max:
        ax.axvline(cruce, color="#d62728", lw=0.6, ls="--")
        ax.annotate(f"{cruce:.2f} mag", (cruce, 0.0), textcoords="offset points",
                    xytext=(4, 7), fontsize=6.5, color="#d62728")
    elif contraste_mdot[-1] > 0.0:
        # Con dav_max=2.0 el cruce de la decision B (2.05 mag, 2026-10-14) quedaba
        # fuera del eje y la figura salia sin el sin decir nada.
        print(f"AVISO: el contraste de Mdot no llega a cero antes de {dav_max} mag "
              f"(queda en {contraste_mdot[-1]:.3f} dex); sube dav_max.", file=sys.stderr)
    ax.set_xlim(0.0, dav_max)
    ax.set_xlabel("differential " r"$A_V$ toward " f"{objetos[1].nombre} (mag)")
    ax.set_ylabel("pair contrast (dex)")
    ax.legend(loc="lower left", handlelength=1.8)

    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. nir_spectra — espectros J/H/K publicados y ventanas de los indices de agua
# --------------------------------------------------------------------------

#: intervalo (µm) de cada panel. El indice de agua de cada banda y sus ventanas
#: salen de `scripts/tipo_ir_indices.py` (`BAND_INDEX`, `INDICES`), no se copian.
BANDAS_NIR = {"J": (1.15, 1.36), "H": (1.47, 1.81), "K": (1.95, 2.45)}
#: como se escribe cada indice en la figura.
INDICE_TEX = {"H2O": r"H$_2$O", "H2O-1": r"H$_2$O-1", "H2O-2": r"H$_2$O-2", "H2OD": r"H$_2$OD"}


def normaliza_nir(w_um, flux, indice: str) -> float:
    """Escala que lleva `flux` a media 1 en la ventana del DENOMINADOR de `indice`.

    Con ella, la media del espectro escalado en la ventana del numerador ES el
    indice: la figura deja leer el valor que entra en el tipo IR. La media es
    `tipo_ir_indices.window_mean` (espectro interpolado), la misma del calculo.
    """
    from scripts import tipo_ir_indices as tir

    return 1.0 / tir.window_mean(w_um, flux, *tir.INDICES[indice]["den"])


def nir_spectra(objetos, out: Path, paso=0.75):
    """Espectros J/H/K publicados de los companeros, con las ventanas de los indices.

    Son los del catalogo CDS J/A+A/708/A312 (Hayoz+2026) que declara cada
    `targets/<slug>.json` -> `ir_spectra`: no son producto de la cadena. Se
    desenrojecen con la A_V del run del paper (`h03_av`, la de la Tabla 1, igual
    que `tipo_ir_indices.py lectura`) y se normalizan con `normaliza_nir`. Un
    panel por banda y un espectro por objeto e instrumento, desplazados `paso`.
    """
    from musepipe.targets import load_target
    from scripts import tipo_ir_indices as tir

    cds = tir.DEFAULT_CDS
    if not cds.is_dir():
        raise SystemExit(f"falta {cds}: el catalogo CDS J/A+A/708/A312 no esta en disco")
    con_ir = []
    for obj in objetos:
        perfil = load_target(obj.slug, project_root=ROOT) or {}
        if "ir_spectra" in perfil:
            con_ir.append((obj, perfil["ir_spectra"]["spectra"], float(obj.config["h03_av"])))
    if not con_ir:
        raise SystemExit("ningun objeto del paper declara `ir_spectra` en targets/")

    fig, axes = plt.subplots(1, len(BANDAS_NIR), figsize=(ANCHO_DOBLE_IN, 3.0))
    for ax, (banda, (lo, hi)) in zip(axes, BANDAS_NIR.items()):
        indice = tir.BAND_INDEX[banda]
        ventanas = tir.INDICES[indice]
        ax.axvspan(*ventanas["den"], color="0.88", lw=0, zorder=0)
        ax.axvspan(*ventanas["num"], color="0.70", lw=0, zorder=0)
        curvas = [(i, obj, spec, av) for i, (obj, specs, av) in enumerate(con_ir)
                  for spec in specs.values() if spec["band"] == banda]
        # el primer objeto del paper arriba, como en el resto de figuras
        techo = -np.inf
        for k, (i, obj, spec, av) in enumerate(curvas):
            w, f, e = tir.load(cds, spec["file"])
            fd, ed = tir.deredden(w, f, av), tir.deredden(w, e, av)
            escala = normaliza_nir(w, fd, indice)
            dy = (len(curvas) - 1 - k) * paso
            y, ey = fd * escala + dy, ed * escala
            ax.fill_between(w, y - ey, y + ey, color=_color(i), alpha=0.25, lw=0)
            ax.plot(w, y, color=_color(i), lw=0.8)
            # el rotulo sobre el maximo del tramo que ocupa, para no pisar la curva
            izq = (w >= lo) & (w <= lo + 0.55 * (hi - lo))
            # solo el instrumento («Gemini/NIFS» -> «NIFS»); el pie da los telescopios
            ax.annotate(f"{obj.nombre}, {spec['instrument'].split('/')[-1]}",
                        (lo + 0.02 * (hi - lo), float(np.max(y[izq])) + 0.03),
                        fontsize=6, color=_color(i), va="bottom")
            techo = max(techo, float(np.max(y + ey)))
        ax.set_xlim(lo, hi)
        ax.set_ylim(top=techo + 0.22)
        for rotulo, ventana in (("den", ventanas["den"]), ("num", ventanas["num"])):
            ax.annotate(rotulo, (0.5 * sum(ventana), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                        fontsize=5.5, color="0.3")
        ax.set_title(f"{banda} band: {INDICE_TEX.get(indice, indice)}", loc="left")
        ax.set_xlabel(r"wavelength ($\mu$m)")
    axes[0].set_ylabel(r"$F_\lambda$ / $\langle F_\lambda\rangle_{\rm den}$ + offset")

    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figs. companion_type_nir y companion_type_combined — la Fig. 5 con el IR
# --------------------------------------------------------------------------

def _companion_type_plantillas(objetos, out: Path, modo: str, etiqueta_y: str, xlim=(-1.0, 14.5), av_fija=True):
    """La Fig. 5 (`companion_type`) para el ajuste de plantillas de `scripts/tipo_ir_plantillas.py` a la A_V
    adoptada (la del apéndice B y la Tabla B.1): una curva por biblioteca, con su Δχ² respecto de su propio
    mínimo dividido por el χ²_ν mínimo del ajuste conjunto. El ajuste se rehace aquí con la misma función
    que fija la Tabla B.1 (`ajuste`, comprobada por `tests/test_tipo_ir_plantillas.py`), no se copia.
    `av_fija=False` (2026-11-11): el mismo ajuste con A_V libre; el título de cada panel da entonces también la A_V
    de la mejor plantilla."""
    from musepipe.constants import spt_code as _codigo
    from scripts import tipo_ir_plantillas as tp

    n = len(objetos)
    fig, axes = plt.subplots(1, n, figsize=(ANCHO_DOBLE_IN, 2.35), sharey=True, squeeze=False)
    axes = axes[0]
    for i, obj in enumerate(objetos):
        r = tp.ajuste(obj.slug, modo, av_fija=av_fija)
        ax = axes[i]
        for j, (lib, prueba) in enumerate(r["bibliotecas"].items()):
            familia = tp.FAMILIAS[lib]
            c = _color_bib(familia, j)
            mk = MARCA_BIBLIOTECA.get(familia, "o")
            pares = sorted((_codigo(sp), float(v)) for sp, v in prueba["dchi2_by_spt"].items())
            x = np.array([q[0] for q in pares]); y = np.array([q[1] for q in pares])
            ax.plot(x, y, color=c, lw=0.8, marker=mk, ms=2.6, mew=0, zorder=3)
            for xb in {float(x.min()), float(x.max())}:
                if xlim[0] <= xb <= xlim[1]:
                    yb = float(y[np.argmin(np.abs(x - xb))])
                    ax.plot([xb], [yb], ls="none", marker=mk, ms=6.0, mfc="white", mec=c, mew=0.9, zorder=4)
            iv = prueba["spt_interval"]
            ax.plot([iv[0], iv[1]], [0, 0], color=c, lw=2.2, solid_capstyle="butt", zorder=5)
            ax.plot([prueba["spt_best_code"]], [0], ls="none", marker=mk, ms=5.0, color=c, mec="white",
                    mew=0.5, zorder=6)
            etq = f"{_nombre_bib(familia)}: {prueba['spt_best']}" + (" (edge)" if prueba["edge"] else "")
            ax.plot([], [], color=c, marker=mk, ms=3.0, lw=0.8, label=etq)
        ax.set_yscale("symlog", linthresh=10.0, linscale=0.6)
        ax.set_ylim(-1.0, 3e6)               # techo más alto que la Fig. 5: la leyenda va arriba
        ax.axhline(1.0, color="0.55", lw=0.5, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        ticks = [0, 2, 4, 6, 8, 10, 12, 14]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["M0", "M2", "M4", "M6", "M8", "L0", "L2", "L4"])
        ax.set_xlabel("Spectral type")
        ax.set_title(f"{obj.nombre}: best {r['tipo']['spt']}"
                     + ("" if av_fija else f", $A_V$ = {r['tipo']['av']:.1f} mag"), pad=3)
        # solo las bibliotecas: los marcadores huecos y la línea de Δχ² = 1 los explica el pie
        ax.legend(loc="upper left", handlelength=1.4, fontsize=6.5, labelspacing=0.25, borderaxespad=0.3)
    axes[0].set_ylabel(etiqueta_y)
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(out, pad_inches=0.04)
    plt.close(fig)


def companion_type_nir(objetos, out: Path):
    """La Fig. 5 con los espectros J/H/K publicados solos."""
    _companion_type_plantillas(objetos, out, "ir", r"$\Delta\chi^2/\chi^2_{\nu,\min}$ (near-IR)")


def companion_type_combined(objetos, out: Path):
    """La Fig. 5 con MUSE y los espectros J/H/K publicados juntos."""
    _companion_type_plantillas(objetos, out, "combinado", r"$\Delta\chi^2/\chi^2_{\nu,\min}$ (MUSE + near-IR)")


def companion_type_joint(objetos, out: Path):
    """La Fig. 5 del paper desde el 2026-11-11 (pedido del autor: el ajuste conjunto en todo): MUSE y los espectros
    J/H/K juntos, como `companion_type_combined`, pero con A_V LIBRE (una sola para todos los espectros)."""
    _companion_type_plantillas(objetos, out, "combinado", r"$\Delta\chi^2/\chi^2_{\nu,\min}$ (MUSE + near-IR)",
                               av_fija=False)


# --------------------------------------------------------------------------
# Fig. teff_corner — las cadenas de la T_eff del apéndice B
# --------------------------------------------------------------------------

#: color y trazo por rejilla de atmósferas. El par pasa el validador de daltonismo; el trazo distingue las
#: rejillas también sin color.
ESTILO_REJILLA = {"btsettl": ("#1f77b4", "-"), "drift": ("#ff7f0e", "--")}
#: los parámetros del corner: columna de las muestras (None = Δ, derivado por muestra) y etiqueta
PARAMETROS_CORNER = (("teff", r"$T_{\rm eff}$ (K)"), ("logg", r"$\log g$"), ("r_rj", r"$R$ ($R_{\rm Jup}$)"),
                     ("av", r"$A_V$ (mag)"), ("rk", r"$r_K$"), (None, r"$\Delta$ (dex)"))


#: Fig. teff_corner_data: color, trazo y nombre por conjunto de datos (`teff_bayes.py ajusta --datos`). Todos los
#: datos llevan el color de BT-Settl en teff_corner, que es la misma cadena.
ESTILO_DATOS = {"todo": ("#1f77b4", "-"), "ir": ("#d55e00", "--"), "muse": ("#009e73", "-.")}
NOMBRE_DATOS = {"todo": "MUSE + near-IR", "ir": "Near-IR only", "muse": "MUSE only"}
#: sin r_K: sin ningún espectro IR no es un parámetro del ajuste
PARAMETROS_CORNER_DATOS = tuple(p for p in PARAMETROS_CORNER if p[0] != "rk")


def _muestras_corner(d, entrada, parametros):
    """Las columnas de `parametros` de la corrida `d` (None = Δ, de `teff_bayes.margen_de_corrida`, el mismo cálculo
    que da la Tabla B.5)."""
    from scripts import teff_bayes as tb

    z = np.load(d["_npz"])
    nombres = list(z["nombres"])
    return np.column_stack([z["muestras"][:, nombres.index(p)] if p else tb.margen_de_corrida(d, entrada)
                            for p, _ in parametros])


def _series_corner(cadenas, slug):
    """Rejilla -> muestras (n, 6) del ajuste de `slug` con el prior en A_V: T_eff, log g, R, A_V, r_K y Δ."""
    from scripts import teff_bayes as tb

    entrada = tb.entrada_margen(slug)
    series = {}
    suyas = [d for d in tb._carga(cadenas) if d["slug"] == slug and tb._de_la_tabla(d) and d.get("av_fija") is None]
    tb.forma_peso(suyas, f"las cadenas con prior de {slug} en {cadenas}")   # nunca las dos formas del peso por banda
    for d in suyas:
        rejilla = d.get("rejilla", "btsettl")
        if rejilla in series:
            raise SystemExit(f"dos cadenas con prior de {slug} y {rejilla} en {cadenas}: pasa una sola muestra")
        series[rejilla] = _muestras_corner(d, entrada, PARAMETROS_CORNER)
    if not series:
        raise SystemExit(f"no hay cadenas de {slug} con el prior en A_V en {cadenas}")
    return series


def _series_corner_datos(cadenas, slug, rejilla="btsettl"):
    """Conjunto de datos -> muestras (n, 5) del ajuste de `slug` con `rejilla`, a R = 500 y con el prior en A_V:
    T_eff, log g, R, A_V y Δ, con todos los espectros, solo MUSE y solo J/H/K."""
    from scripts import teff_bayes as tb

    entrada = tb.entrada_margen(slug)
    series = {}
    suyas = [d for d in tb._carga(cadenas)
             if not (d["slug"] != slug or d["modo"] != "libre" or d.get("av") != "primaria" or d.get("verdad")
                     or d.get("av_fija") is not None or d.get("rejilla", "btsettl") != rejilla
                     or d.get("r_analisis", 500) != 500 or tb._es_variante(d))]
    tb.forma_peso(suyas, f"las cadenas con prior de {slug} y {rejilla} en {cadenas}")   # nunca las dos formas del peso
    for d in suyas:
        datos = d.get("datos", "todo")
        if datos in series:
            raise SystemExit(f"dos cadenas con prior de {slug}, {rejilla} y datos {datos} en {cadenas}")
        series[datos] = _muestras_corner(d, entrada, PARAMETROS_CORNER_DATOS)
    if set(series) != set(ESTILO_DATOS):
        raise SystemExit(f"{slug}: faltan cadenas con prior de {rejilla} con datos "
                         f"{sorted(set(ESTILO_DATOS) - set(series))} en {cadenas}")
    return {k: series[k] for k in ESTILO_DATOS}


def _rangos_corner(series, cola=0.002, margen=0.10):
    """Por parámetro, el rango que cubre todas las rejillas: del cuantil `cola` al `1 - cola` de la unión, más un
    `margen` relativo. Sin él, `corner` toma el de cada serie y la segunda recorta la primera."""
    todas = np.vstack(list(series.values()))
    lo, hi = np.quantile(todas, [cola, 1 - cola], axis=0)
    pad = margen * (hi - lo)
    return [(float(a - p), float(b + p)) for a, b, p in zip(lo, hi, pad)]


def _dibuja_corner(fig, series, titulo, parametros=PARAMETROS_CORNER, estilos=None, nombres=None):
    """Un corner en `fig` (figura o subfigura) con una serie por clave de `series` (por defecto, rejillas):
    contornos que encierran el 68 y el 95 % de las muestras e histogramas de cada parámetro, con el mismo rango
    para todas. Los histogramas van normalizados a área unidad: las cadenas tienen distinto número de muestras.
    `estilos` (clave -> color, trazo) y `nombres` (clave -> leyenda) son los de las rejillas si no se dan."""
    import corner
    from scripts import teff_bayes as tb

    estilos = estilos or ESTILO_REJILLA
    nombres = nombres or tb.NOMBRE_REJILLA
    rangos = _rangos_corner(series)
    for clave, muestras in series.items():
        color, trazo = estilos[clave]
        corner.corner(muestras, fig=fig, range=rangos, bins=30, smooth=1.0, levels=(0.68, 0.95), color=color,
                      plot_datapoints=False, plot_density=False, fill_contours=False, max_n_ticks=3,
                      labels=[e for _, e in parametros], label_kwargs=dict(fontsize=7), labelpad=0.12,
                      contour_kwargs=dict(linewidths=0.8, linestyles=trazo),
                      hist_kwargs=dict(lw=0.8, ls=trazo, density=True))
    # `corner` fija el alto de cada histograma con la ULTIMA serie, que recortaba a las anteriores
    n = len(parametros)
    for i in range(n):
        ax = fig.axes[i * (n + 1)]
        ax.set_ylim(0, 1.1 * max(float(pt.get_path().vertices[:, 1].max()) for pt in ax.patches))
    for ax in fig.axes:
        ax.tick_params(labelsize=5.5, length=2.0)
    fig.suptitle(titulo, fontsize=8)
    fig.legend(handles=[Line2D([], [], color=estilos[k][0], ls=estilos[k][1], lw=0.9, label=nombres[k])
                        for k in series],
               loc="upper right", bbox_to_anchor=(0.97, 0.88))


def teff_corner(objetos, out: Path, cadenas):
    """Las distribuciones posteriores del ajuste de la T_eff con el prior en A_V (apéndice B, Tabla B.5): un
    corner por compañero, con BT-Settl y DRIFT-PHOENIX superpuestos. Las cadenas son las de `teff_bayes.py
    ajusta` en los directorios `cadenas`; no son productos de la cadena y no viven en runs/."""
    fig = plt.figure(figsize=(ANCHO_DOBLE_IN, 0.56 * ANCHO_DOBLE_IN))
    subfiguras = fig.subfigures(1, len(objetos), wspace=0.03, squeeze=False)[0]
    for sub, obj in zip(subfiguras, objetos):
        _dibuja_corner(sub, _series_corner(cadenas, obj.slug), obj.nombre)
    fig.savefig(out)
    plt.close(fig)


def teff_corner_data(objetos, out: Path, cadenas, rejilla="btsettl"):
    """Como teff_corner, con una rejilla y tres conjuntos de datos superpuestos: todos los espectros, solo los J/H/K
    y solo MUSE (pedido del autor 2026-10-16 tras la reunión con Claudio; figura pedida el 2026-10-18). Sin r_K,
    que sin espectros IR no es un parámetro. La del paper es la de BT-Settl (Fig. B.5)."""
    from scripts import teff_bayes as tb

    nombre = tb.NOMBRE_REJILLA.get(rejilla) or tb.REJILLAS[rejilla]["nombre"]
    fig = plt.figure(figsize=(ANCHO_DOBLE_IN, 0.56 * ANCHO_DOBLE_IN))
    subfiguras = fig.subfigures(1, len(objetos), wspace=0.03, squeeze=False)[0]
    for sub, obj in zip(subfiguras, objetos):
        _dibuja_corner(sub, _series_corner_datos(cadenas, obj.slug, rejilla), f"{obj.nombre}, {nombre}",
                       parametros=PARAMETROS_CORNER_DATOS, estilos=ESTILO_DATOS, nombres=NOMBRE_DATOS)
    fig.savefig(out)
    plt.close(fig)


def teff_corner_data_ames_cond(objetos, out: Path, cadenas):
    """La misma figura con AMES-Cond, la otra rejilla que cubre los dos compañeros a R = 500 sin tocar sus bordes
    (Tabla B.7). Pedida por el autor el 2026-10-21: «otro plot como Fig. B.5 pero con otro modelo que no sea
    DRIFT-PHOENIX»."""
    teff_corner_data(objetos, out, cadenas, rejilla="ames_cond")


# --------------------------------------------------------------------------

#: nombre del PDF -> funcion, en el orden en que aparecen en el paper.
FIGURAS = {
    "fov_redband": fov_redband,
    "spectra_halpha": spectra_halpha,
    "full_spectra": full_spectra,
    "hbeta_limit": hbeta_limit,
    "control_ring": control_ring,
    "psf_radial": psf_radial,
    "primary_variability": primary_variability,
    "template_comparison": template_comparison,
    "companion_type": companion_type,
    "null_distributions": null_distributions,
    "injection_throughput": injection_throughput,
    "mdot_mass_plane": mdot_mass_plane,
    "contrast_curves": contrast_curves,
    "psf_chromatic": psf_chromatic,
    "extinction": extinction,
    "nir_spectra": nir_spectra,
    "companion_type_nir": companion_type_nir,
    "companion_type_combined": companion_type_combined,
    "companion_type_joint": companion_type_joint,
    "teff_corner": teff_corner,
    "teff_corner_data": teff_corner_data,
    "teff_corner_data_ames_cond": teff_corner_data_ames_cond,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(ROOT / "paper" / "figures"),
                    help="donde se escriben los PDF (por defecto paper/figures)")
    ap.add_argument("--figure", action="append", choices=sorted(FIGURAS),
                    help="dibuja solo esta figura (repetible); por defecto todas")
    ap.add_argument("--literature", default=str(ROOT / "paper" / "literature_mdot.csv"),
                    help="CSV de la compilacion de literatura para mdot_mass_plane")
    ap.add_argument("--teff-chains", type=Path, action="append", default=None,
                    help="directorio de `teff_bayes.py ajusta` para teff_corner (repetible: uno por rejilla)")
    ap.add_argument("--project-root", default=None,
                    help="raiz que contiene runs/ (por defecto la del repo; "
                         "necesaria al dibujar desde un worktree)")
    ap.add_argument("--list", action="store_true",
                    help="lista las figuras y el run de cada objeto, y sale")
    args = ap.parse_args(argv)

    global PROYECTO
    if args.project_root:
        PROYECTO = Path(args.project_root).resolve()
    objetos = objetos_del_paper()
    if args.list:
        for o in objetos:
            print(f"{o.orden}. {o.nombre:<12} run={o.run_id}")
        for n in FIGURAS:
            print(f"   figures/{n}.pdf")
        return 0

    estilo_aa()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    nombres = args.figure or list(FIGURAS)

    for nombre in nombres:
        destino = outdir / f"{nombre}.pdf"
        fn = FIGURAS[nombre]
        if nombre == "mdot_mass_plane":
            fn(objetos, destino, literatura=Path(args.literature))
        elif nombre.startswith("teff_corner"):
            if not args.teff_chains:
                raise SystemExit(f"{nombre} necesita las cadenas de `teff_bayes.py ajusta`: --teff-chains DIR"
                                 " (repetible). No viven en runs/, asi que no hay un directorio por defecto.")
            fn(objetos, destino, cadenas=args.teff_chains)
        else:
            fn(objetos, destino)
        print(f"{nombre:<22} -> {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
