#!/usr/bin/env python3
"""Re-corre la cadena C1 → G5 de un run, en serie y con bitácora.

    python scripts/rerun_chain.py --run-id ROXs12b_realigned
    python scripts/rerun_chain.py --run-id ROXs12b_realigned --desde D2 --hasta G5
    python scripts/rerun_chain.py --run-id ROXs12b_realigned --solo C1,F1 --dry-run

**En serie a propósito**: nunca dos etapas escribiendo el mismo run a la vez
(`AGENTS.md` / `CLAUDE.md`). Cada etapa se lanza como un proceso aparte, con lo
que un fallo de una no se lleva por delante a las demás ni deja el intérprete
con estado a medias.

Se niega, antes de lanzar nada, a re-correr un run `legacy` y un run que enlace
productos de otro (un enlace simbolico que sale del run): las etapas escriben a
traves del enlace, en el otro run.

Escribe `rerun_log.json` en el directorio del run (`runs/<RUN>/logs/`): por
etapa, `rc`, segundos y si el QC se reescribió — que es la única prueba de que
la etapa hizo algo. La bitácora se **acumula** entre invocaciones. Para parar
limpio entre etapas: crear el fichero `PARAR` junto a la bitácora.

Ninguna etapa hace checkpoint interno: la que esté corriendo cuando se corte la
máquina pierde su trabajo y vuelve a empezar. Lo que sí sobrevive es todo lo
anterior, y `--saltar-hechos` lo aprovecha para reanudar sin repetirlo:

    python scripts/rerun_chain.py --run-id X --desde C1 --hasta E6 --saltar-hechos

Salta una etapa solo si la bitácora la da con `rc=0` y QC reescrito **y** ese
QC sigue en disco sin haber retrocedido en el tiempo. No mira si el código o
las entradas han cambiado desde entonces: es para reanudar una corrida cortada,
no para decidir qué hace falta re-correr.

**Para en la primera etapa que falle**: `rc ≠ 0`, o `rc = 0` sin reescribir su
QC (la etapa no hizo nada). Lo que va detrás consume ese producto, y correrlo
sobre el de la pasada anterior da un resultado con `rc = 0` que mezcla dos
pasadas (punto 16 de la auditoría del 2026-11-18; cambio 12 de la re-corrida
final, 2026-12-21). Es la regla del conductor de sesión de la re-corrida del
2026-11-21 (`~/muse_noche_20261121_recorrida/cadena_recorrida.py`), que recorrió
con ella cuatro runs enteros sin pararse. Sale con 1 si para por un fallo, para
poder encadenarlo; `PARAR` sigue siendo una parada limpia (sale con 0).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from musepipe.stage_registry import by_id  # noqa: E402

PY = sys.executable

#: La cadena, en orden. `(id, comando, QC que tiene que reescribirse)`.
#: El id es el del **registro de etapas**, que es la fuente de verdad: si una
#: etapa se renombra ahí, `tests/test_rerun_chain.py` lo caza antes que una
#: corrida de madrugada.
CADENA: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("C1", (PY, "-m", "musepipe.stages.stage_e01_psf", "--run-id", "{run}"),
     "stages/stage_e01_qc.json"),
    # C1p justo despues de C1 y antes de C1b: rehace la posicion del compañero con la
    # PSF que C1 acaba de ajustar, y con `companion_position_from = "psf"` la leen C1b,
    # C2-C7, E1b, E2, E4, E4b y E4r (cambio 7 de la re-corrida final). Sin el knob no
    # la lee nadie y no corre (`APLICA`).
    ("C1p", (PY, "-m", "musepipe.stages.stage_c1p_psf_position", "--run-id", "{run}"),
     "stages/stage_c1p_psf_position_qc.json"),
    # C1b justo despues de C1: resta la PSF de cada exposicion con el modelo que C1
    # acaba de ajustar, y C3 (`optimal_psfsub`) consume su cubo si existe. Faltaba
    # aqui, y re-correr desde C1 dejaba a C3 sobre el cubo de la PSF VIEJA (el lote
    # de la re-corrida del 2026-11-21 la corrio aparte por eso). Es opcional en el
    # registro: solo corre en los runs que la tienen (`APLICA`).
    ("C1b", (PY, "-m", "musepipe.stages.stage_e01b_perobs_subtract", "--run-id", "{run}"),
     "stages/stage_e01b_qc.json"),
    ("04b", (PY, "-m", "musepipe.stages.stage04b_local_surface", "--run-id", "{run}"),
     "stages/stage04b_qc.json"),
    ("C2", (PY, "-m", "musepipe.stages.stage_x01_aperture", "--run-id", "{run}"),
     "stages/spec_aperture_qc.json"),
    ("C3", (PY, "-m", "musepipe.stages.stage_x02_optimal", "--run-id", "{run}"),
     "stages/spec_optimal_qc.json"),
    ("C4", (PY, "-m", "musepipe.stages.stage_x03_psffit", "--run-id", "{run}"),
     "stages/spec_psffit_qc.json"),
    ("C5", (PY, "-m", "musepipe.stages.stage_x04_sgf", "--run-id", "{run}"),
     "stages/spec_sgf_qc.json"),
    ("C6", (PY, "-m", "musepipe.stages.stage_x05_lpm", "--run-id", "{run}"),
     "stages/spec_lpm_qc.json"),
    # E4 y G1 ANTES que D1, aunque la letra diga lo contrario. E3 divide su limite de
    # flujo por el throughput que E4 escribe en
    # `tables/injection_throughput_by_method.csv`, y E4 no lee nada de E3: con el
    # orden por numero, E3 leia el throughput de la corrida ANTERIOR (2026-08-20:
    # un Mdot con un throughput un 13-17 % mas bajo del que E4 acababa de medir).
    # Y D1 lee de G1 los pares validados y la correlacion de los canales, y G1 necesita
    # la tabla de E4: con G1 despues de D1, D1 caia a n_eff/n = 1 y a un solo par
    # (los tres runs nuevos de noviembre de 2026). E4 lee solo productos de B y C, y
    # G1 los de C4, 04b, B2 y E4: no hay ciclo. La cadena se ordena por dependencia,
    # no por nombre (`tests/test_rerun_chain.py`); D1 para si falta G1.
    ("E4", (PY, "-m", "musepipe.stages.stage_h04_injection", "--run-id", "{run}"),
     "stages/stage_h04_qc.json"),
    ("G1", (PY, "scripts/run_g1.py", "--run-id", "{run}"),
     "stages/stage_g1_qc.json"),
    ("D1", (PY, "-m", "musepipe.stages.stage_x10_compare", "--run-id", "{run}"),
     "stages/stage_x10_qc.json"),
    ("D2", (PY, "-m", "musepipe.stages.stage_x11_calibrate", "--run-id", "{run}"),
     "stages/stage_x11_qc.json"),
    ("E1", (PY, "-m", "musepipe.stages.stage_h01_detect", "--run-id", "{run}"),
     "stages/stage_h01_qc.json"),
    # E4r justo despues de E1: inyecta la linea con la fuente de R de C2 y la filtra
    # como E1 (centro de E1, error y canales de D2), y su rendimiento lo leen E3 y G2
    # para los metodos de `h04r_apply_to_methods` (cambio 5 de la re-corrida final).
    # Sin el knob no la lee nadie y no corre (`APLICA`). E1b y E2 no la usan.
    ("E4r", (PY, "-m", "musepipe.stages.stage_h04r_response_injection", "--run-id", "{run}"),
     "stages/stage_h04r_qc.json"),
    ("E1b", (PY, "-m", "musepipe.stages.stage_h01b_fovmap", "--run-id", "{run}"),
     "stages/stage_h01b_qc.json"),
    ("E2", (PY, "-m", "musepipe.stages.stage_h02_artifacts", "--run-id", "{run}"),
     "stages/stage_h02_qc.json"),
    ("E3", (PY, "-m", "musepipe.stages.stage_h03_limits", "--run-id", "{run}"),
     "stages/stage_h03_qc.json"),
    ("E5", (PY, "-m", "musepipe.stages.stage_h05_contrast", "--run-id", "{run}"),
     "stages/stage_h05_qc.json"),
    ("E6", (PY, "-m", "musepipe.stages.stage_h06_roc", "--run-id", "{run}"),
     "stages/stage_h06_qc.json"),
    ("F1", (PY, "scripts/build_report.py", "--run-id", "{run}"),
     "report/run_summary.json"),
    ("G0", (PY, "scripts/run_g0.py", "--run-id", "{run}"),
     "stages/stage_g0_qc.json"),
    ("G2", (PY, "-c", "from musepipe.stages.stage_g2_measure_lines import run_stage_g2;"
                      " print(run_stage_g2('{run}'))"),
     "stages/stage_g2_qc.json"),
    # G3: la elige el run, no el conductor. Hay dos —la rodaja de acreción y el
    # «G3 real», que ademas ajusta plantillas, atmósferas y tracks— y fijar la
    # rodaja aquí DEGRADABA en silencio a los objetos que tienen el segundo:
    # ROXs 42B b pasaba de un QC con `atmo`, `spt`, `mass_coverage_by_family` y
    # manifiestos con sha256 a uno sin nada de eso, y con `rc=0`. Decide
    # `g3_entry_point`, por lo que el run DECLARA.
    ("G3", (PY, "-c", "from musepipe.stages.stage_g3_assemble import run_stage_g3;"
                      " print(run_stage_g3('{run}'))"),
     "stages/stage_g3_qc.json"),
    ("G4", (PY, "-c", "from musepipe.stages.stage_g4_classify import run_stage_g4;"
                      " print(run_stage_g4('{run}'))"),
     "stages/stage_g4_classification.json"),
    ("G5", (PY, "scripts/build_characterization.py", "--run-id", "{run}"),
     "report/characterization/characterization_summary.json"),
)

IDS = tuple(etapa for etapa, _cmd, _qc in CADENA)


def _config(run_dir: Path) -> dict:
    """La clave `config` del run, cruda (sin la pila cientifica); {} si no se puede leer."""
    try:
        cfg = json.loads((run_dir / "config" / "config.json").read_text(encoding="utf-8")).get("config", {})
    except (OSError, ValueError):
        return {}
    return cfg if isinstance(cfg, dict) else {}


def no_aplica_c1b(run_dir: Path) -> str | None:
    """`None` si C1b toca en este run; si no, el motivo para no correrla.

    Toca si el run ya la tiene (su QC o su cubo en `stages/`) y C3 usa ese cubo
    (`x02_psfsub_per_observation`, por defecto verdadero). Un run que nunca la tuvo
    no la estrena aqui: C3 resta sobre el combinado y ya lo declara en su QC.
    """
    stages = run_dir / "stages"
    if not ((stages / "stage_e01b_qc.json").exists() or (stages / "cube_psfsub_perobs.fits").exists()):
        return "el run no tiene C1b (ni su QC ni stages/cube_psfsub_perobs.fits)"
    if _config(run_dir).get("x02_psfsub_per_observation", True) is False:
        return "C3 no usa el cubo de C1b (x02_psfsub_per_observation = false)"
    return None


def no_aplica_c1p(run_dir: Path) -> str | None:
    """`None` si C1p toca: el run declara `companion_position_from = "psf"`.

    Con cualquier otro valor la etapa no corre aqui y lo dice: un valor que no es
    "b3" ni "psf" lo rechaza la primera etapa que lo lee (`musepipe/positions.py`),
    no este conductor, que no carga la pila cientifica.
    """
    valor = _config(run_dir).get("companion_position_from")
    if valor == "psf":
        return None
    return f"nadie lee C1p (companion_position_from = {valor!r}; solo con \"psf\")"


def no_aplica_e4r(run_dir: Path) -> str | None:
    """`None` si E4r toca: el run declara `h04r_apply_to_methods` no vacio.

    Un valor mal formado (una cadena, un metodo que no es `aperture`) hace correr la
    etapa, que lo rechaza con su motivo y para la cadena: mejor que saltarla y que E3
    pare despues por no encontrarla.
    """
    valor = _config(run_dir).get("h04r_apply_to_methods")
    if valor:
        return None
    return f"nadie lee E4r (h04r_apply_to_methods = {valor!r})"


#: Etapas opcionales del registro: etapa -> funcion(run_dir) que da el motivo para no
#: correrla, o None si toca. Una etapa que no toca queda en la bitacora como `no_aplica`.
APLICA = {"C1p": no_aplica_c1p, "C1b": no_aplica_c1b, "E4r": no_aplica_e4r}


def qc_del_registro(etapa: str) -> tuple[str, ...]:
    """Los QC que el registro acepta para una etapa: el suyo y sus alias."""
    spec = by_id(etapa)
    return tuple(q for q in ((spec.qc,) + tuple(spec.qc_aliases)) if q)


def selecciona(desde: str | None, hasta: str | None, solo: str | None):
    """El tramo de cadena que se va a correr."""
    if solo:
        quiere = {s.strip() for s in solo.split(",") if s.strip()}
        desconocidas = quiere - set(IDS)
        if desconocidas:
            raise SystemExit(f"etapas desconocidas: {sorted(desconocidas)}; hay {list(IDS)}")
        return [e for e in CADENA if e[0] in quiere]
    i0 = IDS.index(desde) if desde else 0
    i1 = IDS.index(hasta) + 1 if hasta else len(CADENA)
    if i1 <= i0:
        raise SystemExit(f"--desde {desde} va después de --hasta {hasta}")
    return list(CADENA[i0:i1])


def comprueba_run(run_dir: Path, run_id: str) -> None:
    """Un run legacy es de solo lectura: parar ANTES de lanzar nada."""
    cfg = run_dir / "config" / "config.json"
    if not cfg.exists():
        raise SystemExit(f"no encuentro {cfg}")
    meta = json.loads(cfg.read_text(encoding="utf-8")).get("meta", {})
    if meta.get("legacy") is True:
        raise SystemExit(
            f"{run_id} está marcado `legacy: true` en su config: es un run histórico y no se"
            " reescribe. Si de verdad hay que re-correrlo, quita la marca a mano y asume lo"
            " que significa.")


#: Donde escriben las etapas (y este conductor, su bitacora).
CARPETAS_ESCRITAS = ("stages", "tables", "plots", "report", "logs")


def enlaces_hacia_fuera(run_dir: Path) -> list[tuple[str, str]]:
    """Los enlaces simbolicos del run que apuntan FUERA de el: (ruta relativa, destino).

    Las etapas escriben con `open(..., "w")`, `write_text` o `savez`, y todos
    siguen el enlace: re-correr una etapa en un run que enlaza los productos de
    otro reescribe los de ese otro. Paso el 2026-10-15: los runs de prueba
    `ROXs12b_fondo_barrido_20260911` y `ROXs42Bb_memtest_20260911` enlazan 124
    productos cada uno de su run padre, y su G4 quedo escrito en
    `ROXs42Bb_realigned`, el run del paper. Lo deshizo de casualidad la cadena
    del padre, que corrio despues.

    Que `runs/<RUN>` sea el mismo un enlace (a `/mnt/2TB`) es lo normal y no
    cuenta: se compara contra el run ya resuelto. Un enlace que se queda dentro
    del run tampoco.
    """
    real = run_dir.resolve()
    fuera = []
    for sub in CARPETAS_ESCRITAS:
        carpeta = run_dir / sub
        if carpeta.is_symlink():
            candidatos = [carpeta]
        elif carpeta.is_dir():
            candidatos = sorted(carpeta.rglob("*"))
        else:
            continue
        for p in candidatos:
            if not p.is_symlink():
                continue
            destino = p.resolve()
            if destino != real and real not in destino.parents:
                fuera.append((str(p.relative_to(run_dir)), str(destino)))
    return fuera


def comprueba_enlaces(run_dir: Path, run_id: str) -> None:
    """Un run que enlaza productos de otro no se re-corre: parar ANTES de lanzar nada."""
    fuera = enlaces_hacia_fuera(run_dir)
    if fuera:
        ejemplos = "; ".join(f"{rel} -> {destino}" for rel, destino in fuera[:3])
        raise SystemExit(
            f"{run_id} tiene {len(fuera)} enlaces simbolicos que salen del run ({ejemplos}"
            f"{'; ...' if len(fuera) > 3 else ''}). Una etapa corrida aqui escribiria a traves"
            " de ellos en los productos de OTRO run. Sustituye los enlaces por copias, o corre"
            " la etapa en un run que no enlace nada fuera de si.")


def bitacora_previa(logs: Path) -> list[dict]:
    """Las filas que dejaron invocaciones anteriores, si las hay.

    Hasta ahora la bitacora se SOBRESCRIBIA en cada invocacion, asi que
    reanudar una cadena cortada perdia el registro de lo ya hecho — justo lo
    que hace falta para saber por donde seguir. Ahora se acumula.
    """
    fichero = logs / "rerun_log.json"
    if not fichero.exists():
        return []
    try:
        datos = json.loads(fichero.read_text(encoding="utf-8"))
    except ValueError:
        return []
    return [f for f in datos if isinstance(f, dict)] if isinstance(datos, list) else []


def etapas_hechas(previas: list[dict], run_dir: Path) -> dict[str, dict]:
    """Etapa -> ultima fila que la da por terminada Y sigue respaldada por su QC.

    No basta con que la bitacora diga `rc=0`: el QC tiene que seguir en disco y
    no haber RETROCEDIDO en el tiempo. Si alguien restaura un snapshot encima
    del run, el mtime del QC vuelve atras y la etapa deja de contar como hecha,
    que es exactamente lo que se quiere — el producto que hay ya no es el que
    escribio aquella corrida.
    """
    hechas: dict[str, dict] = {}
    for fila in previas:
        if fila.get("rc") != 0 or not fila.get("qc_reescrito"):
            continue
        marca = fila.get("qc_mtime")
        qc = run_dir / str(fila.get("qc", ""))
        if marca is None or not qc.exists():
            continue
        if qc.stat().st_mtime + 1e-6 >= float(marca):
            hechas[str(fila.get("etapa"))] = fila
    return hechas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--desde", default=None, choices=IDS, metavar="ETAPA")
    ap.add_argument("--hasta", default=None, choices=IDS, metavar="ETAPA")
    ap.add_argument("--solo", default=None, help="lista separada por comas")
    ap.add_argument("--dry-run", action="store_true", help="imprime el plan y no lanza nada")
    ap.add_argument("--saltar-hechos", action="store_true", dest="saltar_hechos",
                    help="salta las etapas que la bitacora ya da por terminadas"
                         " (rc=0, QC reescrito y ese QC todavia en disco)")
    ap.add_argument("--project-root", default=str(ROOT))
    args = ap.parse_args(argv)

    raiz = Path(args.project_root).resolve()
    run_dir = raiz / "runs" / args.run_id
    sel = selecciona(args.desde, args.hasta, args.solo)
    comprueba_run(run_dir, args.run_id)
    comprueba_enlaces(run_dir, args.run_id)

    logs = run_dir / "logs"
    parar = logs / "PARAR"
    previas = bitacora_previa(logs)
    hechas = etapas_hechas(previas, run_dir) if args.saltar_hechos else {}
    print(f"cadena de {args.run_id}: {len(sel)} etapas ({sel[0][0]} → {sel[-1][0]})", flush=True)
    if hechas:
        ya = [e for e, _c, _q in sel if e in hechas]
        print(f"  --saltar-hechos: {len(ya)} ya en la bitácora ({', '.join(ya) or '-'})", flush=True)
    if args.dry_run:
        for etapa, cmd, qc in sel:
            no_aplica = APLICA[etapa](run_dir) if etapa in APLICA else None
            marca = "NO APL" if no_aplica else "SALTA " if etapa in hechas else "      "
            print(f"  {marca} {etapa:4s} {qc:52s} {' '.join(cmd).replace('{run}', args.run_id)[:70]}")
        print("\n--dry-run: no se ha lanzado nada.")
        return 0

    logs.mkdir(parents=True, exist_ok=True)
    nuevas, t_total, fallos, saltadas, no_aplican = [], time.time(), 0, 0, 0
    pendientes = [e for e, _c, _q in sel]

    def guarda():
        """La bitacora, con lo previo delante: se acumula, no se pisa."""
        (logs / "rerun_log.json").write_text(
            json.dumps(previas + nuevas, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")

    for etapa, cmd, qc_rel in sel:
        pendientes.remove(etapa)
        if parar.exists():
            print(f"{parar.name} presente: parada limpia antes de {etapa}.", flush=True)
            break
        no_aplica = APLICA[etapa](run_dir) if etapa in APLICA else None
        if no_aplica:
            no_aplican += 1
            nuevas.append({"etapa": etapa, "rc": 0, "segundos": 0.0, "qc_reescrito": False,
                           "qc": qc_rel, "no_aplica": no_aplica})
            print(f"  {etapa:4s} NO APLICA      -   {no_aplica}", flush=True)
            guarda()
            continue
        if etapa in hechas:
            saltadas += 1
            nuevas.append({"etapa": etapa, "rc": 0, "segundos": 0.0,
                           "qc_reescrito": False, "qc": qc_rel, "saltada": True,
                           "saltada_por": hechas[etapa].get("terminado_utc")})
            print(f"  {etapa:4s} SALTA          -   {qc_rel}", flush=True)
            guarda()
            continue
        qc = run_dir / qc_rel
        antes = qc.stat().st_mtime if qc.exists() else 0.0
        t0 = time.time()
        proc = subprocess.run([c.replace("{run}", args.run_id) for c in cmd],
                              cwd=raiz, capture_output=True, text=True)
        dt = time.time() - t0
        reescrito = qc.exists() and qc.stat().st_mtime > antes
        fila = {"etapa": etapa, "rc": proc.returncode, "segundos": round(dt, 1),
                "qc_reescrito": bool(reescrito), "qc": qc_rel,
                # Lo que `--saltar-hechos` necesita para decidir si esta fila
                # todavia describe lo que hay en disco.
                "qc_mtime": qc.stat().st_mtime if qc.exists() else None,
                "terminado_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        if proc.returncode != 0:
            fila["stderr"] = proc.stderr[-2000:]
        falla = proc.returncode != 0 or not reescrito
        if falla:
            fallos += 1
            # Lo que no se corre por este fallo, para que la bitacora lo diga.
            fila["para_la_cadena"] = True
            fila["no_corridas"] = list(pendientes)
        nuevas.append(fila)
        marca = ("OK " if not falla else "rc!=0" if proc.returncode else "SIN QC")
        print(f"  {etapa:4s} {marca:6s} {dt:7.1f}s   {qc_rel}", flush=True)
        if proc.returncode != 0 and proc.stderr.strip():
            print("      " + proc.stderr.strip().splitlines()[-1][:200], flush=True)
        guarda()
        if falla:
            motivo = f"rc={proc.returncode}" if proc.returncode else "rc=0 sin reescribir su QC"
            print(f"PARADA en {etapa} ({motivo}): no se corre lo que sigue"
                  f" ({', '.join(pendientes) or '-'}).", flush=True)
            break

    corridas = [f for f in nuevas if not f.get("saltada") and not f.get("no_aplica")]
    ok = sum(1 for f in corridas if f["rc"] == 0 and f["qc_reescrito"])
    extra = (f"; {saltadas} saltadas" if saltadas else "") + (f"; {no_aplican} no aplican" if no_aplican else "")
    parada = next((f for f in corridas if f.get("para_la_cadena")), None)
    if parada is not None:
        extra += f"; PARADA en {parada['etapa']}, {len(parada['no_corridas'])} sin correr"
    print(f"\ntotal {time.time() - t_total:.0f}s; {ok} de {len(corridas)} con rc=0 y QC reescrito{extra}"
          f"  ·  bitácora en {logs / 'rerun_log.json'}", flush=True)
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
