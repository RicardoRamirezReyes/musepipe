"""La versión del paper con las decisiones tomadas, para los tests de datos reales que comparan las cifras de la T_eff con
el texto del paper (autor, 2026-12-14: «hay que ajustar los tests a la nueva versión, con las decisiones que se tomaron»;
«ahora, sin tocar targets/»).

Hasta la re-corrida final, `targets/` de main sigue en los runs viejos (PR #169: moverlo rompe ~30 tests que fijan cifras
de esos runs, y se acordó que va con la re-corrida) y el factor de la noche mala de ROXs 12 b vive en `MUSE_FACTOR_LINEA`.
Esta versión reúne, sin tocar `targets/`:

- decisión 5 (2026-11-05): el peso por banda es la forma de referencia; la forma sin el peso va aparte;
- los runs del paper: ROXs 42B b sin la banda (2026-11-13) y ROXs 12 b sin las dos exposiciones a 270° (2026-11-17);
- la regla por rejilla (2026-11-26): DRIFT-PHOENIX y Diamondback en aire; las cadenas finales, con y sin el peso, son
  los espejos de `~/muse_sesion_20261126/lectura/espejos_final` (con el árbol de carpetas de las de siempre);
- la noche mala de ROXs 12 b (2026-12-02): `MUSE_FACTOR_LINEA=ROXs12b_sin270_20261115:1.04651`;
- el texto: `paper-peso/main.tex`, el único que tiene hoy el apéndice B (el paper final aún no lo tiene).

Las rutas se cambian con `MUSE_TEFF_ESPEJOS` y `MUSE_PAPER_TEX`. `arma_raiz` hace una raíz temporal con `runs/` (enlace a
los de la raíz del proyecto) y una copia de `targets/` con `paper.run` en los runs del paper: los scripts leen los objetos
y los runs de la raíz que se les pasa, no del código. Con la re-corrida final, `targets/` pasa a los runs del paper y el
factor entra en la cadena: entonces este módulo sobra."""
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
ESPEJOS = Path(os.environ.get("MUSE_TEFF_ESPEJOS", "~/muse_sesion_20261126/lectura/espejos_final")).expanduser()
#: las cinco carpetas de cadenas del paper (las 167 cadenas c0 y las 22 que no leen MUSE), como en `teff_cifras_texto`
CARPETAS = ("muse_noche_20261024_c4/cadenas", "muse_sesion_20261018/teff_datos_logg5/res",
            "muse_sesion_20261016/teff_datos/res_drift", "muse_noche_20261021/res", "muse_sesion_20261014/teff_mcmc/res")
CADENAS_CON_PESO = [ESPEJOS / "con_peso" / c for c in CARPETAS]
CADENAS_SIN_PESO = [ESPEJOS / "sin_peso" / c for c in CARPETAS]
TEX = Path(os.environ.get("MUSE_PAPER_TEX", "~/Offline_MUSE/MusePipeline/paper-peso/main.tex")).expanduser()
#: {slug: run del paper}
RUNS = {"ROXs12b": "ROXs12b_sin270_20261115", "ROXs42Bb": "ROXs42Bb_sinbanda_20261111"}
FACTOR_LINEA = "ROXs12b_sin270_20261115:1.04651"


def falta(proyecto: Path, sin_peso: bool = False) -> str | None:
    """Por qué no se puede armar esta versión en `proyecto` (la raíz con `runs/`), o None."""
    carpetas = CADENAS_CON_PESO + (CADENAS_SIN_PESO if sin_peso else [])
    if not all(c.is_dir() for c in carpetas):
        return f"faltan las cadenas finales del paper en {ESPEJOS} (MUSE_TEFF_ESPEJOS)"
    if not TEX.is_file():
        return f"falta el texto del paper {TEX} (MUSE_PAPER_TEX)"
    if not all((Path(proyecto) / "runs" / r).is_dir() for r in RUNS.values()):
        return f"faltan los runs del paper en {Path(proyecto) / 'runs'} (MUSE_PROJECT_ROOT)"
    return None


def arma_raiz(proyecto: Path) -> Path:
    """Una raíz temporal: `runs/` enlazado a los de `proyecto` y `targets/` de este clon con `paper.run` en los runs
    del paper. Va dentro de una carpeta que enlaza también `../Data` de `proyecto`, porque los runs declaran rutas
    relativas a la raíz (`g3_libraries_root: ../Data/external_libraries`). Quien la pide borra `raiz.parent`
    (`borra_raiz`)."""
    proyecto = Path(proyecto).resolve()
    base = Path(tempfile.mkdtemp(prefix="version_paper_"))
    raiz = base / "raiz"
    raiz.mkdir()
    if (proyecto.parent / "Data").is_dir():
        (base / "Data").symlink_to(proyecto.parent / "Data", target_is_directory=True)
    (raiz / "runs").symlink_to(proyecto / "runs", target_is_directory=True)
    (raiz / "targets").mkdir()
    con_paper = set()
    for f in sorted((REPO / "targets").glob("*.json")):
        d = json.loads(f.read_text())
        if "paper" in d:
            d["paper"]["run"] = RUNS[f.stem]
            con_paper.add(f.stem)
        (raiz / "targets" / f.name).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    if con_paper != set(RUNS):
        borra_raiz(raiz)
        raise RuntimeError(f"targets/ declara el paper en {sorted(con_paper)}, no en {sorted(RUNS)}")
    return raiz


def borra_raiz(raiz: Path) -> None:
    """Borra lo que hizo `arma_raiz` (los enlaces, no lo enlazado)."""
    base = Path(raiz).parent
    if base.name.startswith("version_paper_"):
        shutil.rmtree(base)


def factor_linea():
    """El factor de la noche mala de ROXs 12 b, mientras dura el `with` (los scripts lo leen en cada llamada)."""
    return mock.patch.dict(os.environ, {"MUSE_FACTOR_LINEA": FACTOR_LINEA})
