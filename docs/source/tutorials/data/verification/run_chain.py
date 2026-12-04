'''
Run the RadCalNet-OC production chain on the input file of the verification kit.

Usage (from any folder)::

    python run_chain.py [input file] [output folder]

Defaults: ``input/VEIT_lev20_verification_input.nc`` of the kit and ``./my_products``. The output folder gets the
same tree as the official products and as ``reference/``::

    <output folder>/daily/VEIT/<yyyy>/<mm>/<dd>/VEIT_radcalnet-oc_lev20_<yyyymmdd>_inc10nm_res10nm.nc
    <output folder>/daily_glint_filtered/VEIT/<yyyy>/<mm>/<dd>/...   (measurements without strong sunglint)

The steps are those of ``radcalnet_oc.products.make_products`` (the batch processing of the official products),
for measurements read from a file instead of the AERONET-OC database: one month at a time, simulation
(``simulate_month``), 10 nm bands (``to_10nm``), daily files and their sunglint-filtered copy (``write_daily``).
Then compare with the reference: ``python check_products.py <output folder>``.

Needs radcalnet_oc with the full TOA look-up table and invRrs (versions: see README.md).
'''
import logging
import sys
from pathlib import Path

import xarray as xr

from radcalnet_oc.products import simulate_month, to_10nm, write_daily
from radcalnet_oc.reconstruction import Reconstruction

HERE = Path(__file__).resolve().parent
INPUT = HERE / 'input' / 'VEIT_lev20_verification_input.nc'
SITE, NAME, LEVEL = 'AAOT', 'VEIT', 'lev20'   # AERONET-OC station, RadCalNet site code, AERONET-OC level


def run(input_file=INPUT, odir='my_products'):
    '''
    Make the daily products of the measurements of ``input_file`` in ``odir`` (existing files are overwritten).

    :return: ``odir``
    '''
    with xr.open_dataset(input_file) as f:
        inputs = f.load()
    reconstruction = Reconstruction()
    for month, records in inputs.groupby(inputs.time.dt.strftime('%Y-%m')):
        db = simulate_month(records, reconstruction)
        if db is None:   # fewer than 2 valid measurements in the month
            continue
        db.attrs.update(site=NAME, aeronet_oc_site=SITE, aeronet_oc_level=LEVEL, geometry='nadir view')
        n_days, n_times, n_kept = write_daily(to_10nm(db), odir, NAME, LEVEL, overwrite=True)
        print(f'{month}: {n_days} day(s), {n_times} measurement(s), {n_kept} kept after the sunglint filter')
    return odir


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    args = sys.argv[1:]
    run(*(args[:1] or [INPUT]), *(args[1:2] or ['my_products']))
