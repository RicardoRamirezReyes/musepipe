"""Un flat de crepúsculo (DPR TYPE = FLAT,SKY) no es un flat de lámpara (auditoría del 2026-11-09, punto 1).

`esorex_driver.normalize_muse_tag` reconocía TWILIGHT/SKYFLAT/«SKY FLAT», pero ESO marca los flats de crepúsculo
como `FLAT,SKY`, así que caían en `FLAT`: la noche 2022-08-28 de ROXs 42B combinó 11 FLAT,LAMP con 10 FLAT,SKY en el
master flat. Ahora son `TWILIGHT`, también al leer un inventario guardado antes del arreglo.

`ReducciónReal42BbTests` (marca `external_data`) relee las cabeceras de los 21 flats de ese SOF.
"""
import csv
import os
import tempfile
import unittest
from pathlib import Path

import pytest
from astropy.io import fits

from musepipe.reduction.esorex_driver import (
    RawRecord,
    is_sky_flat,
    normalize_muse_tag,
    read_inventory_csv,
    write_inventory_csv,
)

#: El SOF del flat de la noche 2022-08-28 de ROXs 42B (`flat.sof` de la reducción por noche): 11 FLAT,LAMP
#: (2022-08-28T11 UT) y 10 FLAT,SKY (2022-08-28T22 UT), leídos de las cabeceras el 2026-11-09.
SOF_42BB_0828 = Path(os.environ.get(
    "MUSE_42BB_FLAT_SOF",
    "/mnt/2TB/MUSE_work/ROXs42Bb_raw_reduction_by_night/night_2022-08-28/sof/flat.sof",
))


def _cabecera(dpr_type, dpr_catg="CALIB"):
    h = fits.Header()
    h["HIERARCH ESO DPR TYPE"] = dpr_type
    h["HIERARCH ESO DPR CATG"] = dpr_catg
    return h


class EtiquetaTests(unittest.TestCase):
    def test_flat_sky_es_crepusculo(self):
        for dpr in ("FLAT,SKY", "flat,sky", "FLAT, SKY"):
            with self.subTest(dpr=dpr):
                self.assertTrue(is_sky_flat(dpr))
                self.assertEqual(normalize_muse_tag(_cabecera(dpr)), "TWILIGHT")

    def test_flat_de_lampara_sigue_siendo_flat(self):
        self.assertFalse(is_sky_flat("FLAT,LAMP"))
        self.assertEqual(normalize_muse_tag(_cabecera("FLAT,LAMP")), "FLAT")

    def test_las_formas_que_ya_se_reconocian_no_cambian(self):
        for dpr in ("TWILIGHT", "SKYFLAT", "SKY FLAT"):
            with self.subTest(dpr=dpr):
                self.assertEqual(normalize_muse_tag(_cabecera(dpr)), "TWILIGHT")


class InventarioGuardadoTests(unittest.TestCase):
    """Un inventario escrito antes del arreglo lleva los FLAT,SKY como FLAT: al leerlo se corrigen."""

    def _registro(self, tag, dpr_type, nombre):
        return RawRecord(path=Path(nombre), tag=tag, dpr_type=dpr_type, dpr_catg="CALIB", pro_catg="",
                         date_obs="2022-08-28T22:00:00", ins_mode="NFM-AO-N", binning="1x1", exptime=10.0,
                         sha256="")

    def test_lee_flat_sky_como_crepusculo(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "raw_inventory.csv"
            write_inventory_csv([
                self._registro("FLAT", "FLAT,SKY", "cielo.fits"),
                self._registro("FLAT", "FLAT,LAMP", "lampara.fits"),
                self._registro("TWILIGHT", "FLAT,SKY", "ya_bien.fits"),
            ], csv_path)
            with csv_path.open(newline="", encoding="utf-8") as f:
                guardadas = {Path(r["file"]).name: r["tag"] for r in csv.DictReader(f)}
            self.assertEqual(guardadas["cielo.fits"], "FLAT")  # el fichero no se reescribe
            leidas = {r.path.name: r.tag for r in read_inventory_csv(csv_path)}
        self.assertEqual(leidas, {"cielo.fits": "TWILIGHT", "lampara.fits": "FLAT", "ya_bien.fits": "TWILIGHT"})


@pytest.mark.external_data
@unittest.skipUnless(SOF_42BB_0828.is_file(), f"falta {SOF_42BB_0828} (MUSE_42BB_FLAT_SOF)")
class ReducciónReal42BbTests(unittest.TestCase):
    def test_el_sof_de_la_noche_mezclaba_lampara_y_crepusculo(self):
        flats = [Path(l.split()[0]) for l in SOF_42BB_0828.read_text().splitlines()
                 if len(l.split()) > 1 and l.split()[1] == "FLAT"]
        faltan = [p for p in flats if not p.is_file()]
        if faltan:
            self.skipTest(f"faltan {len(faltan)} crudos del SOF, p. ej. {faltan[0]}")
        etiquetas = [normalize_muse_tag(fits.getheader(p)) for p in flats]
        self.assertEqual((etiquetas.count("FLAT"), etiquetas.count("TWILIGHT")), (11, 10))


if __name__ == "__main__":
    unittest.main()
