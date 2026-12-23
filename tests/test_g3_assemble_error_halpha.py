"""El QC final de G3 conserva la declaracion del error de Halpha propagado (cambio 17 de la re-corrida final).

La rodaja de acrecion (`stage_g3_accretion`) propaga a L_acc y a Mdot el error del flujo de Halpha, ajuste (+) T (+) q
de E4r (cambio 9), y lo declara en su QC con la clave `halpha_flux_error_propagated`. El orquestador de G3 escribe
despues en ese mismo fichero y solo conserva lo que `_accretion_keys` copia. Esa clave no estaba en la lista: en la
cadena final de ROXs 12 b (2026-12-22) la tabla de G3 llevaba el error (L_acc de Halpha con `err_stat` y `err_sys`) y
`stage_g3_qc.json` no decia de donde salia (comprobacion V1i de la lectura del lote).

Sin la clave en el QC de la rodaja (un run sin E4r), el QC final tiene que ser el de siempre.
"""
from __future__ import annotations

import inspect
import unittest

from musepipe.stages import stage_g3_accretion, stage_g3_assemble
from musepipe.stages.stage_g3_assemble import _accretion_keys

CLAVE = "halpha_flux_error_propagated"
DE_SIEMPRE = {"combined_accretion", "mdot_p50_msun_yr", "mdot_label", "mdot_mr_source", "halpha_flux_source"}


def _rodaja(**extra):
    return {"combined_accretion": {"kind": "detection", "l_acc_lsun": 3.3e-7}, "mdot_p50_msun_yr": 1.6e-13,
            "mdot_mr_source": {"source": "config"}, "halpha_flux_source": "G2 Gaussian fit", **extra}


FILAS = [{"property": "mdot", "value": "1.6e-13", "label": "empirical_inference"}]


class ErrorDeHalphaEnElQcFinalTests(unittest.TestCase):

    def test_sin_la_clave_el_qc_final_es_el_de_siempre(self):
        k = _accretion_keys(_rodaja(), FILAS)
        self.assertEqual(set(k), DE_SIEMPRE)

    def test_el_bloque_propagado_viaja_tal_cual(self):
        bloque = {"line": "Halpha", "flux_frac_stat": 0.0767, "flux_frac_sys": 0.0450, "flux_frac_total": 0.0889,
                  "flux_log_slope": 1.13}
        k = _accretion_keys(_rodaja(**{CLAVE: bloque}), FILAS)
        self.assertEqual(set(k), DE_SIEMPRE | {CLAVE})
        self.assertEqual(k[CLAVE], bloque)

    def test_la_razon_de_no_propagar_tambien_viaja(self):
        # Halpha es una cota de E3 (ROXs 42B b): la rodaja lo dice con un motivo, y el QC final lo conserva.
        motivo = {"reason": "Halpha is not a detection measured by the G2 fit, or not in the combination; nothing to "
                            "propagate"}
        k = _accretion_keys(_rodaja(**{CLAVE: motivo}), FILAS)
        self.assertEqual(k[CLAVE], motivo)

    def test_lo_demas_no_cambia_con_la_clave(self):
        sin = _accretion_keys(_rodaja(), FILAS)
        con = _accretion_keys(_rodaja(**{CLAVE: {"line": "Halpha"}}), FILAS)
        self.assertEqual({c: con[c] for c in DE_SIEMPRE}, sin)

    def test_la_clave_es_la_que_escribe_la_rodaja(self):
        # Si la rodaja cambia el nombre de la clave, este test falla en vez de perderla otra vez en silencio.
        self.assertIn(f'qc["{CLAVE}"]', inspect.getsource(stage_g3_accretion))
        self.assertIn(f'"{CLAVE}"', inspect.getsource(stage_g3_assemble._accretion_keys))

    def test_los_dos_pasos_que_escriben_el_qc_final_usan_la_misma_copia(self):
        # `run_stage_g3_all` y `finalize_systematics_limited` sobrescriben el QC: los dos pasan por `_accretion_keys`.
        for paso in (stage_g3_assemble.run_stage_g3_all, stage_g3_assemble.finalize_systematics_limited):
            self.assertIn("_accretion_keys(", inspect.getsource(paso), paso.__name__)


if __name__ == "__main__":
    unittest.main()
