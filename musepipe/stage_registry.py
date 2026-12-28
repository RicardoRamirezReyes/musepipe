"""Registro declarativo de las etapas de la cadena canónica A1..G5 (+S0/S1).

Fuente única de verdad para la parte *machine-readable* de cada etapa: qué QC
emite, con qué nombres alternativos según el productor, y por qué punto de
entrada se re-ejecuta.

Consumidores:
  * ``scripts/build_review_notebooks.py`` — valida sus entradas contra este
    registro al arrancar (una divergencia aborta la generación).
  * ``notebooks/_nbcommon.py`` — resuelve ``load_qc(relpath)`` -> etapa -> run,
    combinándolo con el manifiesto ``chain`` del run.
  * ``tests/`` — contrato de resolución.

**Solo stdlib**: los notebooks lo importan sin la pila científica.

Motivación (problema P2 del plan `docs/2026-07-24_plan_multiobjeto_notebooks.md`):
los nombres de QC pertenecían al *productor*, no a la *etapa*. A1 emite
``stages/stage00r_qc.json`` por la vía monolítica (``reduce_raw.sh``) y
``cube_telcorr_qc.json`` por la vía cascade (``reduce_cascade.py``), con
esquemas de claves distintos. ``qc_aliases`` modela eso explícitamente.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stage:
    """Una etapa de la cadena."""

    id: str
    slug: str
    block: str
    qc: str | None = None
    #: rutas alternativas del mismo QC lógico, por perfil de reducción
    qc_aliases: tuple[str, ...] = ()
    #: True si la etapa puede no haberse ejecutado sin que eso sea un fallo
    qc_optional: bool = False
    #: tipo de punto de entrada: script | module_main | module_run | pyscript | cli | audit
    exec_kind: str = "audit"
    #: variante de esquema del QC, por perfil de reducción (solo cuando difiere)
    qc_schema_variant: dict[str, str] = field(default_factory=dict)
    #: SECUENCIA de comandos por perfil de reducción, para `exec_kind="launch"`.
    #: Los `{marcadores}` se resuelven contra el config del run que ejecuta la
    #: etapa (ver `notebooks/_nbcommon.launch_command`). Clave "*" = cualquiera.
    #:
    #: Es una tupla y no una cadena porque una etapa puede necesitar VARIOS
    #: comandos: A4 son cinco subcomandos y aquí se publicaba uno, así que
    #: lanzarla desde su notebook no medía M4 ni M5 — y ROXs 42B b estuvo un mes
    #: sin ellas, con `stat_factor_box3` cayendo al 1.0 por defecto y el error
    #: declarado a la mitad del real. Los comandos se ejecutan EN ORDEN y se
    #: abortan al primer fallo. Una etapa de un solo comando lleva una tupla de
    #: un elemento: una sola forma, sin ramas en los consumidores.
    launch: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def qc_paths(self) -> tuple[str, ...]:
        """Todas las rutas bajo las que puede aparecer el QC de esta etapa."""
        return tuple(p for p in (self.qc, *self.qc_aliases) if p)

    @property
    def parameterized(self) -> bool:
        """True si la etapa acepta ``--run-id`` (se puede correr para cualquier objeto).

        Las ``audit`` no se ejecutan: son las que bloquean la exigencia
        "cadena completa desde notebooks" (WP Track E).
        """
        return self.exec_kind in {"script", "module_main", "module_run",
                                  "pyscript", "launch"}


STAGES: tuple[Stage, ...] = (
    # ===================== BLOQUE A — reducción =====================
    Stage("A1", "A1_raw_reduction", "A", "stages/stage00r_qc.json",
          qc_aliases=("cube_telcorr_qc.json",),
          qc_schema_variant={"monolithic": "stage00r_v1", "cascade": "stream_combine_v1"},
          exec_kind="launch",
          launch={
              "monolithic": ("bash scripts/reduce_raw.sh phase0 --run-id {run_id} "
                             "--raw-data-dir {raw_data_dir}",),
              "cascade": ("python scripts/reduce_cascade.py --run-id {run_id} "
                          "--raw-data-dir {raw_data_dir} --work-dir {work_dir} --execute",),
          }),
    # A2/A3 no tienen un QC "canónico" declarado en el builder (sus notebooks
    # auditan el QC de A4 y el del run de reducción), pero sus ficheros existen y
    # deben ser atribuibles a su etapa para que los mensajes y `show_chain` no
    # digan "etapa desconocida". Van como alias, no como `qc`.
    Stage("A2", "A2_sky_zap", "A", None,
          qc_aliases=("stages/stage00s_qc.json",), exec_kind="launch",
          launch={"*": ("bash scripts/sky_zap.sh decision --run-id {run_id} "
                        "--input-cube {cube} --provenance {provenance} "
                        "--output-dir {stage_dir} "
                        "--qc-output {stage_dir}/stage00s_qc.json",)}),
    # `--science-needs-red-continuum` no es opcional aunque lo parezca: es un
    # `store_true`, y sin él `decide_telluric` cortocircuita a
    # `not_needed_science`. Los tres QC de A3 en disco registran `true`, así que
    # el comando de aquí, tal como estaba, NO reproducía el veredicto que
    # documenta. El radio va explícito por lo mismo: el default es 8.0 y las
    # reducciones históricas se lanzaron a mano con 6.0.
    # `{upstream}`/`{upstream_qc}` tampoco son adorno: A3 rechaza un cubo sin
    # procedencia, y CUÁL es la procedencia depende del objeto (ROXs 42B b nunca
    # corrió A2). Con `--upstream A2` escrito a mano, y sin `--qc`, el comando
    # publicado no se podía ejecutar en ningún objeto — se resuelven en
    # `notebooks/_nbcommon._upstream_evidence`.
    # A3 v3 (2026-08-22) lanza `measure`, no `decision`: la etapa dejo de ser «mide
    # la profundidad y decide si hace falta» para ser «ajusta las DOS vias
    # (molecfit y STD_TELLURIC), puntualas con la misma metrica y quedate con la
    # mejor». `decision` sigue existiendo y sigue siendo reproducible — es el
    # comando bajo el que se emitieron los tres QC congelados— pero no es lo que
    # se lanza hoy. `measure` no toca ningun cubo; el que escribe es `apply`, y
    # ese va detras de un checkpoint humano a proposito.
    #
    # El cubo, la posicion de la primaria y el radio ya NO van en el comando: los
    # resuelve `resolve_a3_inputs` desde el run (`cube_files`, `m3_primary_yx`,
    # `a3_radius_px`), que es lo que permite lanzarlo igual en los dos objetos.
    Stage("A3", "A3_telluric", "A", None,
          qc_aliases=("stages/stage00t_qc.json", "stages/stage00t_realigned_qc.json"),
          exec_kind="launch",
          launch={"*": ("bash scripts/telluric.sh measure --run-id {run_id} "
                        "--upstream {upstream} --qc {upstream_qc} "
                        "--qc-output {stage_dir}/stage00t_qc.json",)}),
    # A4 son CINCO subcomandos y aqui se publicaba uno (`m3-flux`), asi que
    # lanzar la etapa desde su notebook no media M4 ni M5. No es cosmetico:
    # C2 lee `m5_stat.status`, y con `unavailable` se queda con la STAT nativa y
    # `stat_factor_box3` cae al 1.0 por defecto — el error a la mitad del real.
    # ROXs 42B b vivio asi un mes (docs/2026-08-24_a4_arrugas_contabilidad_y_suelo.md).
    #
    # El orden importa: M1/M2 y M3 parchean el documento, `m4m5` anade M4/M5 y
    # `finalize` recalcula lo derivado (estado, issues, decision) a partir de las
    # cinco. Poner `finalize` en medio dejaria un rollup de metricas incompletas.
    #
    # `check-cube` NO esta aqui a proposito: reescribe el documento ENTERO y es
    # el paso de arranque, no el de re-medida. Desde 2026-08-24 se niega a borrar
    # metricas ya medidas sin `--force`, asi que incluirlo haria abortar cualquier
    # re-ejecucion en el primer paso. Se lanza a mano la primera vez.
    Stage("A4", "A4_cube_qc", "A", "stages/stage00q_qc.json", exec_kind="launch",
          launch={"*": (
              # M1 (solucion en lambda) y M2 (LSF) desde el airglow por exposicion.
              # `{sky_spectra}` sale de la clave `a4_sky_spectra` del run: esos
              # ficheros viven FUERA del run y no hay forma de derivarlos de el.
              # Si el run no la declara, `launch_command` lo devuelve en `missing`
              # y el notebook se niega a lanzar diciendo que falta.
              "python -m musepipe.qc.cube_qc m1m2-sky "
              "--sky-spectrum {sky_spectra} "
              "--qc-output {stage_dir}/stage00q_qc.json",
              # M3 (flujo absoluto vs Gaia RP). `{m3_cube}` es `m3_cube` del run si
              # lo declara y si no `{cube}`: la curva de crecimiento de la primaria
              # necesita ~3" de radio y el cubo de 200 px solo deja 2" (2026-11-09).
              "python -m musepipe.qc.cube_qc m3-flux --run-id {run_id} "
              "--cube {m3_cube} --aperture-correction growth_curve "
              "--truncation-correction "
              "--qc-output {stage_dir}/stage00q_qc.json",
              # M4 (estadistica de cielo + diagnostico radial) y M5 (factores STAT).
              # La mascara de fuentes la escribe A2 en el mismo `stage_dir`.
              "python -m musepipe.qc.cube_qc m4m5 "
              "--cube {cube} --source-mask {stage_dir}/zap_source_mask.fits "
              "--products-dir {stage_dir} "
              "--qc-output {stage_dir}/stage00q_qc.json",
              # Lo derivado, a partir de las cinco metricas ya escritas.
              "python -m musepipe.qc.cube_qc finalize --run-id {run_id} "
              "--qc-output {stage_dir}/stage00q_qc.json",
          )}),
    # ===================== BLOQUE B — alineado =====================
    Stage("B1", "B1_load_align_crop", "B", "stages/stage01_qc.json", exec_kind="module_run"),
    # B2 escribe su QC con DOS nombres segun cuando se corriera: `stage02_qc.json`
    # es el viejo y `stage02_xcorr_qc.json` el de ahora. ROXs 12 b tiene los dos
    # (identicos byte a byte); ROXs 42B b, corrido el 2026-07-22, solo tiene el
    # viejo — y sin este alias la etapa se leia como NO CORRIDA cuando lo estaba,
    # con sus cuatro productos en disco desde entonces.
    Stage("B2", "B2_xcorr_stripes", "B", "stages/stage02_xcorr_qc.json",
          qc_aliases=("stages/stage02_qc.json",), exec_kind="script"),
    Stage("B3", "B3_localize", "B", "stages/stage01c_qc.json", exec_kind="script"),
    # ===================== BLOQUE C — extracción =====================
    Stage("C1", "C1_chromatic_psf", "C", "stages/stage_e01_qc.json", exec_kind="script"),
    # C1p vuelve a ajustar la posicion del compañero con la PSF de C1 sobre la MISMA
    # imagen residual de B3 (cambio 7 de la re-corrida final): B3 usa una gaussiana
    # porque corre antes de C1. Escribe una copia del QC de B3 con la posicion nueva;
    # las etapas posteriores a C1 la leen SOLO con `companion_position_from = "psf"`
    # (`musepipe/positions.py`). Opcional: sin el knob nadie la lee.
    Stage("C1p", "C1p_psf_position", "C", "stages/stage_c1p_psf_position_qc.json",
          qc_optional=True, exec_kind="module_main"),
    # C1b resta la PSF de cada exposicion y combina despues. Es opcional porque
    # solo aplica a los objetos que declaran exposiciones: un run cuyo cubo no
    # salga de una combinacion por exposiciones no puede tenerlo, y eso no es un
    # fallo de la cadena.
    Stage("C1b", "C1b_perobs_subtract", "C", "stages/stage_e01b_qc.json",
          qc_optional=True, exec_kind="module_main"),
    Stage("04b", "C_04b_local_surface", "C", "stages/stage04b_qc.json", exec_kind="module_main"),
    Stage("C2", "C2_aperture", "C", "stages/spec_aperture_qc.json", exec_kind="script"),
    Stage("C3", "C3_optimal", "C", "stages/spec_optimal_qc.json", exec_kind="script"),
    Stage("C4", "C4_psffit", "C", "stages/spec_psffit_qc.json", exec_kind="script"),
    Stage("C5", "C5_sgf", "C", "stages/spec_sgf_qc.json", qc_optional=True, exec_kind="module_main"),
    Stage("C6", "C6_lpm", "C", "stages/spec_lpm_qc.json", qc_optional=True, exec_kind="module_main"),
    # C7 extrae en CADA exposicion con su propia PSF y combina las MEDIDAS, en vez
    # de combinar los cubos y extraer una vez. No entra en `METHOD_ORDER` a
    # proposito: un metodo nuevo alli se vuelve obligatorio para todos los runs al
    # instante y arrastra D1, D2, E1, E3, E4, G1 y F1. Opcional por el mismo motivo
    # que C1b: solo aplica a objetos que declaran exposiciones.
    Stage("C7", "C7_perexp_combine", "C", "stages/spec_perexp_qc.json",
          qc_optional=True, exec_kind="module_main"),
    # ===================== BLOQUE D — comparación/calibración =====================
    Stage("D1", "D1_method_compare", "D", "stages/stage_x10_qc.json", exec_kind="script"),
    Stage("D2", "D2_calibrate", "D", "stages/stage_x11_qc.json", exec_kind="script"),
    # ===================== BLOQUE E — detección/límites =====================
    Stage("E1", "E1_halpha_detect", "E", "stages/stage_h01_qc.json", exec_kind="script"),
    Stage("E1b", "E1b_fov_detection", "E", "stages/stage_h01b_qc.json",
          qc_optional=True, exec_kind="module_main"),
    Stage("E2", "E2_artifacts", "E", "stages/stage_h02_qc.json", exec_kind="script"),
    Stage("E3", "E3_upper_limits", "E", "stages/stage_h03_qc.json", exec_kind="script"),
    Stage("E4", "E4_injection", "E", "stages/stage_h04_qc.json", exec_kind="script"),
    # E4b inyecta en CADA exposicion con su propia PSF, en vez de en el
    # combinado. No es un knob de E4 a proposito: E3 consume la tabla de
    # throughput de E4, asi que un interruptor de sustrato ahi dentro cambiaria
    # en silencio el limite de Mdot publicado -y el fallback silencioso es la
    # familia de bugs recurrente de este repo-. Opcional por el mismo motivo que
    # C7: solo aplica a objetos que declaran exposiciones.
    Stage("E4b", "E4b_perexp_injection", "E", "stages/stage_h04b_qc.json",
          qc_optional=True, exec_kind="module_main"),
    # E4r mide el throughput de la linea con la MISMA fuente que R (la primaria de
    # cada exposicion ⊗ su borron) sobre C2 por exposicion (cambio 5 de la
    # re-corrida final, decision 2 del autor). Corre despues de D2 y E1 (usa su
    # filtro) y antes de E3. E3 y G2 la leen SOLO para los metodos de
    # `h04r_apply_to_methods`, que es explicito y va al QC de E3; sin el knob,
    # siguen con E4. Opcional: solo existe si C2 corrio por exposicion con R.
    Stage("E4r", "E4r_response_injection", "E", "stages/stage_h04r_qc.json",
          qc_optional=True, exec_kind="module_main"),
    Stage("E5", "E5_contrast_curves", "E", "stages/stage_h05_qc.json",
          qc_optional=True, exec_kind="module_main"),
    Stage("E6", "E6_roc_curves", "E", "stages/stage_h06_qc.json",
          qc_optional=True, exec_kind="module_main"),
    # ===================== BLOQUE F — informe =====================
    Stage("F1", "F1_final_report", "F", "report/run_summary.json", exec_kind="pyscript"),
    # ===================== BLOQUE G — caracterización =====================
    Stage("G0", "G0_real_cube", "G", "stages/stage_g0_qc.json", exec_kind="pyscript"),
    Stage("G1", "G1_extraction_validation", "G", "stages/stage_g1_qc.json", exec_kind="pyscript"),
    Stage("G2", "G2_measure_lines", "G", "stages/stage_g2_qc.json", exec_kind="module_run"),
    Stage("G3", "G3_accretion", "G", "stages/stage_g3_qc.json", exec_kind="module_run"),
    Stage("G4", "G4_classify", "G", "stages/stage_g4_classification.json", exec_kind="module_run"),
    Stage("G5", "G5_final_synthesis", "G",
          "report/characterization/characterization_summary.json", exec_kind="pyscript"),
    # ===================== BLOQUE S — wavesol/mapas =====================
    Stage("S0", "S0_wavesol_map", "S", "stages/stageS0_qc.json", exec_kind="module_main"),
    Stage("S1", "S1_halpha_map", "S", "stages/stageS1_qc.json", exec_kind="module_main"),
)


_BY_ID = {s.id: s for s in STAGES}
_BY_SLUG = {s.slug: s for s in STAGES}
# ruta de QC -> etapa (incluye alias). Una ruta pertenece a una sola etapa.
_BY_QC: dict[str, Stage] = {}
for _s in STAGES:
    for _p in _s.qc_paths:
        _BY_QC.setdefault(_p, _s)


def by_id(stage_id: str) -> Stage | None:
    return _BY_ID.get(stage_id)


def by_slug(slug: str) -> Stage | None:
    return _BY_SLUG.get(slug)


def stage_for_qc(relpath: str) -> Stage | None:
    """Etapa dueña de una ruta de QC (o None si la ruta no está registrada).

    Sirve para que un ``load_qc('stages/stage00r_qc.json')`` sepa que pertenece
    a A1 y consulte ``chain.stage_runs['A1']``.
    """
    return _BY_QC.get(relpath)


def stage_ids() -> tuple[str, ...]:
    return tuple(s.id for s in STAGES)


__all__ = ["Stage", "STAGES", "by_id", "by_slug", "stage_for_qc", "stage_ids"]
