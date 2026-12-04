'''
Build the verification kit of the RadCalNet-OC products (docs/source/tutorials/data/verification): the input file
(AERONET-OC measurements of three days of AAOT / VEIT, read from the AERONET-OC database) and the reference
products made from it by ``run_chain.py`` of the kit.

The three days cover the cases of the sunglint filter at nadir: 10 March 2025 (sun low, every measurement kept),
2 April 2025 (part of the measurements removed) and 2 July 2025 (sun high, every measurement removed: no file in
``daily_glint_filtered``).

Run it with the versions of the official products (radcalnet_oc with the full TOA look-up table, invRrs 1.4.0)
and update the versions in the README of the kit::

    python scripts/verification/make_kit.py
'''
import shutil
import sys
from pathlib import Path

import xarray as xr

from radcalnet_oc.aeronet_oc import aeronet_inputs

KIT = Path(__file__).resolve().parents[2] / 'docs/source/tutorials/data/verification'
DAYS = ['2025-03-10', '2025-04-02', '2025-07-02']

sys.path.insert(0, str(KIT))
import run_chain  # noqa: E402


def main():
    inputs = xr.concat([aeronet_inputs(run_chain.SITE, run_chain.LEVEL, start=d, end=d) for d in DAYS], 'time')
    inputs.attrs = {'title': 'RadCalNet-OC verification kit: input measurements',
                    'source': f'AERONET-OC {run_chain.SITE} {run_chain.LEVEL} (aeronet_oc_db), '
                              'radcalnet_oc.aeronet_oc.aeronet_inputs',
                    'days': ', '.join(DAYS)}
    run_chain.INPUT.parent.mkdir(parents=True, exist_ok=True)
    inputs.to_netcdf(run_chain.INPUT)
    print(f'{run_chain.INPUT}: {inputs.sizes["time"]} measurements')
    reference = KIT / 'reference'
    if reference.exists():
        shutil.rmtree(reference)
    run_chain.run(run_chain.INPUT, reference)


if __name__ == '__main__':
    main()
