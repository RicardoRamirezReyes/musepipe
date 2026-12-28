"""Cambio 19 de la re-corrida final (2026-12-27): en el ajuste en bins de G3, el modelo sobre los MISMOS canales que el dato.

Con ``g3_binned_model = "same_channels"`` la plantilla se prepara en la rejilla de canales y, en cada bin, se promedia sobre los
canales cuya media es el dato. Sin la clave (``"bin_edges"``), lo de siempre: la plantilla se promedia entre los puntos medios de
los centros de los bins que quedan, y junto a un hueco o en un bin con canales enmascarados no cubre lo mismo que el dato.

Lo que se comprueba (invariantes, sin cifras de ningún run):

- ``rebin_for_fit`` dice qué canales entran en cada bin, y son los que promedia.
- Sin la clave nada cambia: mismo espectro de ajuste, mismo modelo, misma calibración del umbral, bit a bit.
- Con la clave el dato binado es el mismo; lejos de los huecos el modelo es el mismo; y una plantilla binada como un dato,
  comparada con su propio modelo, da χ² = 0 (con la receta de siempre no lo da: es el defecto).
- En la calibración del umbral, dos plantillas gemelas dan χ²ν ~ 1 con la clave.
- La etapa escribe ``binned_model`` en su QC solo con la clave.

Medida que motiva el cambio: ``~/muse_sesion_20261227/bondad_mismos_canales/`` (ROXs 12 b, plantilla M8: χ²ν 3.77 → 2.09).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from musepipe.constants import C_KMS, spt_label
from musepipe.models import TemplateSpectrum
from musepipe.models.cache import write_spectrum_npz
from musepipe.models.calibration import calibrate_gof_threshold
from musepipe.models.extinction import CCMExtinction
from musepipe.models.libraries import LibraryDeclaration
from musepipe.models.manifest import write_manifest
from musepipe.models.observed import (MODEL_BINNINGS, fit_spectrum_from_inputs,
                                      model_binning_from_cfg, rebin_for_fit)
from musepipe.models.prep import (bin_channel_model, prepare_template_base,
                                  prepare_template_base_same_channels)
from musepipe.models.template_fit import base_for_fit, fit_templates
from musepipe.models.templates import EmpiricalTemplateLibrary
from tests._datos import bibliotecas_g3, raiz_proyecto, requiere, runs_del_paper

LSF = 2.3
N_BIN = 20
HA = 6562.8
BANDA = (6860.0, 6960.0)          # una «banda telúrica» enmascarada entera
_WT = np.arange(6200.0, 7900.0, 0.5)      # rejilla de las plantillas
_N = 1200
_WAVE = 6300.0 + 1.25 * np.arange(_N)     # canales del dato: 6300–7798.75 Å


def _tflux(code, ha=3.0, hondo=0.5):
    """Continuo con una banda que crece con el subtipo, una línea de emisión propia en Hα y estructura dentro de la banda enmascarada."""
    cont = (_WT / 6300.0) ** 1.5
    banda = 1.0 - 0.04 * code * np.exp(-0.5 * ((_WT - 7400.0) / 60.0) ** 2)
    emision = ha * np.exp(-0.5 * ((_WT - HA) / 1.5) ** 2)
    telurica = 1.0 - hondo * np.exp(-0.5 * ((_WT - 0.5 * sum(BANDA)) / 25.0) ** 2)
    return cont * (banda * telurica + emision)


def _mascara(wave=_WAVE):
    m = np.abs(wave - HA) <= HA * 300.0 / C_KMS          # la ventana de la línea, ±300 km/s
    return m | ((wave >= BANDA[0]) & (wave <= BANDA[1]))


def _cov(n=_N, ratio=0.69):
    return {"block_bounds": np.array([[0, n]]), "n_eff_over_n_by_block": np.array([ratio])}


def _plantilla(code=5.0, **kw):
    return TemplateSpectrum(_WT, _tflux(code, **kw), {})


def _inputs(flux=None, *, err_frac=0.01, mask=None):
    """Entradas por canal como las de `load_fit_inputs`; por defecto la plantilla M5 a la resolución del dato, sin ruido."""
    if flux is None:
        flux, _ = prepare_template_base(_plantilla(), _WAVE, lsf_fwhm_A=LSF)
    err = np.full(_N, err_frac * float(np.nanmean(flux)))
    return {"wave": _WAVE, "flux": np.asarray(flux, float), "err": err, "err_column": "e",
            "mask": _mascara() if mask is None else mask, "mask_prov": {}, "bad_mask": None, "cov": _cov()}


def _fs(inputs, modo=None, n=N_BIN):
    kw = {} if modo is None else {"model_binning": modo}
    return fit_spectrum_from_inputs(inputs, n_channels=n, wave_range=[_WAVE[0], _WAVE[-1]], **kw)


def _limpios(members):
    """Bins enteros (N_BIN canales) con los dos vecinos enteros y contiguos: lejos de todo hueco."""
    entero = np.array([len(m) == N_BIN for m in members])
    pega = np.array([members[i][-1] + 1 == members[i + 1][0] for i in range(len(members) - 1)])
    ok = entero.copy()
    ok[0] = ok[-1] = False
    ok[1:-1] &= entero[:-2] & entero[2:] & pega[:-1] & pega[1:]
    return ok


def _lib(tmp, name, objetos, gravity="young"):
    """`objetos`: lista de (code, kwargs de `_tflux`). Biblioteca declarada, en aire, más fina que el dato."""
    fam = Path(tmp) / name
    fam.mkdir()
    rels = []
    for k, (c, kw) in enumerate(objetos):
        rel = f"t{k}_{spt_label(float(c))}.npz"
        write_spectrum_npz(fam / rel, _WT, _tflux(c, **kw), {"spt": spt_label(float(c)), "object": f"obj{k}"})
        rels.append(rel)
    write_manifest(fam, rels)
    decl = LibraryDeclaration(name=name, subdir=name, gravity_class=gravity, citation=f"cite {name}",
                              wave_frame="air", resolution_R=9000.0)
    return EmpiricalTemplateLibrary(fam, gravity_class=gravity, citation="x", version="v", declaration=decl)


# --------------------------------------------------------------------------- #
# rebin_for_fit dice qué canales entran en cada bin
# --------------------------------------------------------------------------- #
class MiembrosDelBinTests(unittest.TestCase):
    def test_los_miembros_son_los_canales_que_se_promedian(self):
        inp = _inputs()
        rng = np.random.default_rng(3)
        flux = inp["flux"] * (1.0 + 0.05 * rng.standard_normal(_N))
        reb = rebin_for_fit(_WAVE, flux, inp["err"], inp["mask"], inp["cov"], n_channels=N_BIN,
                            wave_range=[_WAVE[0], _WAVE[-1]])
        mm = reb["members"]
        self.assertEqual(len(mm), reb["n_bins"])
        np.testing.assert_allclose([_WAVE[m].mean() for m in mm], reb["wave_bin"], rtol=0, atol=1e-9)
        np.testing.assert_allclose([flux[m].mean() for m in mm], reb["flux_bin"], rtol=1e-13)
        todos = np.concatenate(mm)
        self.assertFalse(inp["mask"][todos].any())                 # ningún canal enmascarado entra
        self.assertEqual(todos.size, np.unique(todos).size)        # y ninguno entra dos veces
        # hay bins parciales (la ventana de la línea) y bins que faltan (la banda): el caso que importa
        self.assertTrue(any(len(m) < N_BIN for m in mm))
        self.assertLess(reb["n_bins"], _N // N_BIN)

    def test_canal_a_canal_cada_bin_es_su_canal(self):
        inp = _inputs()
        reb = rebin_for_fit(_WAVE, inp["flux"], inp["err"], inp["mask"], inp["cov"], n_channels=1,
                            wave_range=[_WAVE[0], _WAVE[-1]])
        self.assertTrue(all(len(m) == 1 for m in reb["members"]))
        np.testing.assert_array_equal(_WAVE[np.concatenate(reb["members"])], reb["wave_bin"])


# --------------------------------------------------------------------------- #
# la clave y lo que no cambia sin ella
# --------------------------------------------------------------------------- #
class ClaveTests(unittest.TestCase):
    def test_sin_la_clave_lo_de_siempre(self):
        self.assertEqual(MODEL_BINNINGS[0], "bin_edges")
        self.assertEqual(model_binning_from_cfg({}), "bin_edges")
        self.assertEqual(model_binning_from_cfg({"g3_binned_model": "same_channels"}), "same_channels")
        inp = _inputs()
        a, b = _fs(inp), _fs(inp, "bin_edges")
        for fs in (a, b):
            self.assertFalse(fs.same_channels)
            self.assertIsNone(fs.bin_members)
            self.assertIsNone(fs.channel_wave)
            self.assertNotIn("model_binning", fs.mask_provenance)
        t = _plantilla(6.0)
        viejo, _ = prepare_template_base(t, a.wave_bin, lsf_fwhm_A=LSF, target_fwhm_A=None, template_fwhm_A=None)
        nuevo, _ = base_for_fit(t, a, lsf_fwhm_A=LSF)
        np.testing.assert_array_equal(nuevo, viejo)

    def test_un_valor_desconocido_es_un_error(self):
        inp = _inputs()
        with self.assertRaises(RuntimeError):
            model_binning_from_cfg({"g3_binned_model": "otra"})
        with self.assertRaises(RuntimeError):
            _fs(inp, "otra")
        with tempfile.TemporaryDirectory() as tmp:
            lib = _lib(tmp, "young", [(5.0, {}), (5.0, {})])
            with self.assertRaises(RuntimeError):
                calibrate_gof_threshold(lib, inp, wave_range=[_WAVE[0], _WAVE[-1]], n_channels=N_BIN, lsf_fwhm_A=LSF,
                                        extinction=CCMExtinction(3.1, citation="c"), av_axis=[0.0], data_frame="air",
                                        n_draws=1, model_binning="otra")

    def test_el_dato_binado_es_el_mismo(self):
        inp = _inputs()
        a, b = _fs(inp), _fs(inp, "same_channels")
        self.assertTrue(b.same_channels)
        self.assertEqual(b.mask_provenance["model_binning"], "same_channels")
        for k in ("wave_bin", "flux_bin", "err_bin", "dof_weight"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        self.assertEqual((a.n_bins, a.n_eff, a.n_dof), (b.n_bins, b.n_eff, b.n_dof))
        np.testing.assert_array_equal(b.channel_wave, _WAVE)
        self.assertEqual(len(b.bin_members), b.n_bins)

    def test_el_ajuste_canal_a_canal_no_lleva_miembros(self):
        fs = _fs(_inputs(), "same_channels", n=1)
        self.assertFalse(fs.same_channels)
        self.assertNotIn("model_binning", fs.mask_provenance)


# --------------------------------------------------------------------------- #
# el modelo en los mismos canales
# --------------------------------------------------------------------------- #
class ModeloMismosCanalesTests(unittest.TestCase):
    def setUp(self):
        self.t = _plantilla()
        self.inp = _inputs()                       # la misma plantilla, canal a canal, sin ruido
        self.viejo = _fs(self.inp)
        self.nuevo = _fs(self.inp, "same_channels")
        self.b_viejo, _ = base_for_fit(self.t, self.viejo, lsf_fwhm_A=LSF)
        self.b_nuevo, _ = base_for_fit(self.t, self.nuevo, lsf_fwhm_A=LSF)

    def test_cierre_la_plantilla_contra_si_misma(self):
        flux, err = self.nuevo.flux_bin, self.nuevo.err_bin
        # con la clave: el modelo ES el dato, en todos los bins
        np.testing.assert_allclose(self.b_nuevo, flux, rtol=1e-12)
        # con la receta de siempre no cierra, y por mucho, en el bin de la línea y junto a la banda
        r = (flux - self.b_viejo) / err
        self.assertGreater(float(np.max(np.abs(r))), 10.0)
        i_ha = int(np.argmin(np.abs(self.viejo.wave_bin - HA)))
        self.assertLess(r[i_ha], -10.0)            # la emisión propia de la plantilla contra un dato sin la línea
        junto = np.abs(self.viejo.wave_bin - BANDA[0]) < 30.0
        self.assertGreater(float(np.max(np.abs(r[junto]))), 3.0)

    def test_cierre_en_fit_templates(self):
        from musepipe.models.template_fit import _template_items, declared_prep_kwargs
        ext = CCMExtinction(3.1, citation="c")
        with tempfile.TemporaryDirectory() as tmp:
            lib = _lib(tmp, "young", [(4.0, {}), (5.0, {}), (6.0, {})])
            # el dato es la plantilla M5 DE LA BIBLIOTECA (con su resolución declarada), canal a canal y sin ruido
            m5 = [it[3] for it in _template_items(lib, True) if it[1] == "M5"][0]
            canal, _ = prepare_template_base(m5, _WAVE, lsf_fwhm_A=LSF, **declared_prep_kwargs(m5, "air"))
            inp = _inputs(canal)
            kw = dict(av_axis=[0.0], lsf_fwhm_A=LSF, data_frame="air", per_spectrum=True)
            nuevo = fit_templates(_fs(inp, "same_channels"), lib, ext, **kw)
            viejo = fit_templates(_fs(inp), lib, ext, **kw)
        self.assertEqual(nuevo["spt_best"], "M5")
        self.assertLess(nuevo["chi2_min"], 1e-12)
        self.assertAlmostEqual(nuevo["scale_best"], 1.0, places=10)
        self.assertGreater(viejo["chi2_min"], 100.0)          # el mismo dato, la misma plantilla: el defecto

    def test_lejos_de_los_huecos_las_dos_recetas_coinciden(self):
        limpio = _limpios(self.nuevo.bin_members)
        self.assertGreater(int(limpio.sum()), 30)
        np.testing.assert_allclose(self.b_nuevo[limpio], self.b_viejo[limpio], rtol=1e-9)
        self.assertGreater(float(np.max(np.abs(self.b_nuevo[~limpio] / self.b_viejo[~limpio] - 1.0))), 1e-2)

    def test_es_la_media_de_la_plantilla_canal_a_canal(self):
        canal, _ = prepare_template_base(self.t, _WAVE, lsf_fwhm_A=LSF)
        mm = self.nuevo.bin_members
        np.testing.assert_array_equal(self.b_nuevo, [canal[m].mean() for m in mm])
        np.testing.assert_array_equal(self.b_nuevo, bin_channel_model(canal, mm))
        directo, _ = prepare_template_base_same_channels(self.t, _WAVE, mm, lsf_fwhm_A=LSF)
        np.testing.assert_array_equal(self.b_nuevo, directo)

    def test_un_bin_con_un_canal_sin_modelo_no_se_usa(self):
        corta = TemplateSpectrum(_WT[_WT <= 7400.0], _tflux(5.0)[_WT <= 7400.0], {})
        base, _ = base_for_fit(corta, self.nuevo, lsf_fwhm_A=LSF)
        wb = self.nuevo.wave_bin
        self.assertTrue(np.all(np.isfinite(base[wb < 7350.0])))
        self.assertTrue(np.all(np.isnan(base[wb > 7450.0])))
        self.assertTrue(np.isnan(bin_channel_model(np.array([1.0, np.nan, 1.0]), (np.array([0, 1]), np.array([2])))[0]))


# --------------------------------------------------------------------------- #
# la calibración del umbral
# --------------------------------------------------------------------------- #
class CalibracionTests(unittest.TestCase):
    def _kw(self, **extra):
        return dict(wave_range=[_WAVE[0], _WAVE[-1]], n_channels=N_BIN, lsf_fwhm_A=LSF,
                    extinction=CCMExtinction(3.1, citation="c"), av_axis=[0.0], data_frame="air", seed=0, **extra)

    def test_sin_la_clave_la_calibracion_de_siempre(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = _lib(tmp, "young", [(4.0, {}), (5.0, {}), (5.0, {"ha": 1.0}), (6.0, {})])
            inp = _inputs()
            a = calibrate_gof_threshold(lib, inp, n_draws=3, **self._kw())
            b = calibrate_gof_threshold(lib, inp, n_draws=3, model_binning="bin_edges", **self._kw())
        self.assertNotIn("model_binning", a)
        self.assertEqual(a["threshold_proposed"], b["threshold_proposed"])
        self.assertEqual([r["chi2_red_correct"] for r in a["rows"]], [r["chi2_red_correct"] for r in b["rows"]])

    def test_dos_gemelas_dan_chi2_de_ruido_con_la_clave(self):
        # dos plantillas idénticas del mismo subtipo: cada una, con ruido, se ajusta con la otra. Lo único que separa
        # el χ²ν de 1 es la receta: con la de siempre, la emisión de la gemela contra un dato sin la línea.
        with tempfile.TemporaryDirectory() as tmp:
            lib = _lib(tmp, "young", [(4.0, {}), (5.0, {}), (5.0, {}), (6.0, {})])
            inp = _inputs()
            nuevo = calibrate_gof_threshold(lib, inp, n_draws=20, model_binning="same_channels", **self._kw())
            viejo = calibrate_gof_threshold(lib, inp, n_draws=20, **self._kw())
        self.assertEqual(nuevo["model_binning"], "same_channels")
        self.assertEqual(nuevo["n_templates_used"], 2)
        self.assertEqual(nuevo["distribution"]["n"], 40)
        self.assertGreater(nuevo["distribution"]["p50"], 0.8)
        self.assertLess(nuevo["distribution"]["p50"], 1.2)
        self.assertGreater(viejo["distribution"]["p50"], 5.0 * nuevo["distribution"]["p50"])
        self.assertLess(nuevo["threshold_proposed"], viejo["threshold_proposed"])

    def test_canal_a_canal_la_clave_no_hace_nada(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = _lib(tmp, "young", [(5.0, {}), (5.0, {"ha": 1.0})])
            inp = _inputs()
            kw = {**self._kw(), "n_channels": 1}
            a = calibrate_gof_threshold(lib, inp, n_draws=2, **kw)
            b = calibrate_gof_threshold(lib, inp, n_draws=2, model_binning="same_channels", **kw)
        self.assertNotIn("model_binning", b)
        self.assertEqual(a["threshold_proposed"], b["threshold_proposed"])


# --------------------------------------------------------------------------- #
# la etapa
# --------------------------------------------------------------------------- #
class EtapaTests(unittest.TestCase):
    def _run(self, tmp, **cfg_kw):
        from musepipe.stages.stage_g3_template_fit import (compute_stage_g3_template_fit,
                                                           stage_g3_template_fit_paths)
        joven = _lib(Path(tmp), "templates_young", [(c, {}) for c in (3, 4, 5, 5, 6, 6, 7)])
        campo = _lib(Path(tmp), "templates_field", [(c, {"ha": 0.0}) for c in (3, 4, 5, 6, 7)], gravity="field")
        rng = np.random.default_rng(1)
        limpio, _ = prepare_template_base(_plantilla(), _WAVE, lsf_fwhm_A=LSF)
        inp = _inputs(limpio * (1.0 + 0.01 * rng.standard_normal(_N)))
        cfg = {"h01_lsf_fwhm_A": LSF, "g3_atmo_av_axis": [0.0, 1.0, 0.5], "h03_extinction_law_citation": "c",
               "run_id": "syn", "g3_fit_wave_range_A": [float(_WAVE[0]), float(_WAVE[-1])], "g3_gof_bin_channels": N_BIN,
               "g3_gof_calibration_n_draws": 2, **cfg_kw}
        paths = stage_g3_template_fit_paths("syn", project_root=tmp)
        return compute_stage_g3_template_fit(
            cfg, paths, fit_inputs=inp, libraries=[joven, campo],
            fit_spec=fit_spectrum_from_inputs(inp, n_channels=1, wave_range=cfg["g3_fit_wave_range_A"]))[1]

    def test_el_qc_dice_la_receta_solo_con_la_clave(self):
        with tempfile.TemporaryDirectory() as tmp:
            viejo = self._run(tmp)
        with tempfile.TemporaryDirectory() as tmp:
            nuevo = self._run(tmp, g3_binned_model="same_channels")
        self.assertNotIn("binned_model", viejo)
        self.assertNotIn("model_binning", viejo["gof_threshold"]["calibration"])
        self.assertEqual(nuevo["binned_model"]["rule"], "same_channels")
        self.assertEqual(nuevo["gof_threshold"]["calibration"]["model_binning"], "same_channels")
        # el tipo sale del ajuste canal a canal: no cambia
        jv, jn = viejo["library_tests"]["templates_young"], nuevo["library_tests"]["templates_young"]
        self.assertEqual(jv["native_type"], jn["native_type"])
        self.assertEqual(jn["native_type"]["spt_best"], "M5")
        # la bondad sí: con la clave, la plantilla que es el dato da χ²ν de ruido; con la receta de siempre, no
        self.assertLess(jn["binned_gof"]["chi2_red_native_best"], 2.0)
        self.assertGreater(jv["binned_gof"]["chi2_red_native_best"], 5.0 * jn["binned_gof"]["chi2_red_native_best"])

    def test_un_valor_desconocido_para_la_etapa(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._run(tmp, g3_binned_model="otra")


# --------------------------------------------------------------------------- #
# con los runs del paper y las bibliotecas reales (invariantes; no escribe nada)
# --------------------------------------------------------------------------- #
@pytest.mark.external_data
@requiere("bibliotecas")
class RunsRealesTests(unittest.TestCase):
    def _entradas(self, run):
        from musepipe.config import load_run_config
        from musepipe.models.libraries import data_frame
        from musepipe.models.observed import load_fit_inputs
        from musepipe.stages import stage_g3_template_fit as T
        raiz = raiz_proyecto()
        rc = load_run_config(run, project_root=raiz)
        cfg = dict(rc.config)
        cfg.update(run_id=rc.run_id, project_root=str(rc.paths.project_root), g3_libraries_root=str(bibliotecas_g3(run)))
        paths = T.stage_g3_template_fit_paths(run, project_root=raiz)
        inputs = load_fit_inputs(cfg, paths["paths"])
        joven = {x.name: x for x in T._build_libraries(cfg)}["templates_young"]
        return cfg, inputs, joven, data_frame(cfg)

    def test_cierre_y_coincidencia_lejos_de_los_huecos(self):
        from musepipe.models.template_fit import _template_items, declared_prep_kwargs
        for slug, run in runs_del_paper().items():
            with self.subTest(slug=slug, run=run):
                cfg, inputs, joven, dfr = self._entradas(run)
                lsf, wr = float(cfg["h01_lsf_fwhm_A"]), cfg["g3_fit_wave_range_A"]
                mx = float(cfg.get("g3_fit_bin_max_masked_frac", 0.5))
                a = fit_spectrum_from_inputs(inputs, n_channels=N_BIN, wave_range=wr, max_masked_frac=mx)
                b = fit_spectrum_from_inputs(inputs, n_channels=N_BIN, wave_range=wr, max_masked_frac=mx,
                                             model_binning="same_channels")
                for k in ("wave_bin", "flux_bin", "err_bin"):
                    np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
                items = _template_items(joven, True)
                tmpl = items[-1][3]                                  # la más tardía de la biblioteca
                viejo, _ = base_for_fit(tmpl, a, lsf_fwhm_A=lsf, data_frame=dfr)
                nuevo, _ = base_for_fit(tmpl, b, lsf_fwhm_A=lsf, data_frame=dfr)
                limpio = _limpios(b.bin_members)
                self.assertGreater(int(limpio.sum()), 20)
                np.testing.assert_allclose(nuevo[limpio], viejo[limpio], rtol=1e-8)
                # cierre: la plantilla, canal a canal, binada como un dato con la máscara del run
                w = np.asarray(inputs["wave"], float)
                canal, _ = prepare_template_base(tmpl, w, lsf_fwhm_A=lsf, **declared_prep_kwargs(tmpl, dfr))
                sint = {**inputs, "flux": canal, "mask": np.asarray(inputs["mask"], bool) | ~np.isfinite(canal)}
                c = fit_spectrum_from_inputs(sint, n_channels=N_BIN, wave_range=wr, max_masked_frac=mx,
                                             model_binning="same_channels")
                d = fit_spectrum_from_inputs(sint, n_channels=N_BIN, wave_range=wr, max_masked_frac=mx)
                cierre, _ = base_for_fit(tmpl, c, lsf_fwhm_A=lsf, data_frame=dfr)
                np.testing.assert_allclose(cierre, c.flux_bin, rtol=1e-10)
                abierto, _ = base_for_fit(tmpl, d, lsf_fwhm_A=lsf, data_frame=dfr)
                self.assertGreater(float(np.nanmax(np.abs(abierto / d.flux_bin - 1.0))), 1e-2)


if __name__ == "__main__":
    unittest.main()
