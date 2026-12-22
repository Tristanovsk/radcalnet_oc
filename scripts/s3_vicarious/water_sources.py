'''
Water-leaving term of the simulated cases (simulate_cases.py) with another Rrs source and another bidirectional factor.

The water term is proportional to Rrs: the simulations are not repeated, this script writes the factors that multiply
``Rwater`` (source, bidirectional factor, case, band).

Rrs sources: the monthly OC-CCI v6 of the simulations (2022: OLCI-A and OLCI-B only, see the ``*_nobs_sum`` variables of the
files) and the monthly means of 2013-2015, before OLCI, from MODIS-Aqua and VIIRS. Both are normalized (nadir view, sun at zenith).
Bidirectional factor from there to the geometry of the case: clear-water model of invRrs (simulations), f/Q of Morel et al.
(2002) with the Fresnel transmission (``grstbx.brdf``; relative azimuth 0 deg on the backscattering side, the opposite of
radcalnet_oc), or none (sensitivity only).

    python water_sources.py fetch --years 2013 2014 2015 --months DIR           # NOAA ERDDAP, no login, one request at a time
    python water_sources.py factors --cases cases_2022.nc --months DIR --grstbx <grstbx/brdf.py> --out water_factors_2022.nc
'''
import argparse
import importlib.util
import os
import time
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr

BANDS = [412, 443, 490, 510, 560, 665]
URL = 'https://coastwatch.pfeg.noaa.gov/erddap/griddap/pmlEsaCCI60OceanColorMonthly.nc?'
AREA = '[(-24):2:(-30)][(74):2:(81)]'


def fetch(years, folder):
    os.makedirs(folder, exist_ok=True)
    for year in years:
        for month in range(1, 13):
            file = os.path.join(folder, f'{year}-{month:02d}.nc')
            if os.path.exists(file):
                continue
            query = ','.join(f'{v}[({year}-{month:02d}-01)]{AREA}' for v in [f'Rrs_{b}' for b in BANDS] + ['chlor_a'])
            with urllib.request.urlopen(URL + query, timeout=120) as r, open(file + '.tmp', 'wb') as f:
                f.write(r.read())
            os.replace(file + '.tmp', file)
            print(file, flush=True)
            time.sleep(2)


def monthly_mean(years, folder, cases):
    '''Rrs (case, band) of the month and of the 0.5 deg cell of the cases, mean of the years.'''
    years = [xr.concat([xr.load_dataset(os.path.join(folder, f'{y}-{m:02d}.nc')).squeeze('time', drop=True)
                        for m in range(1, 13)], 'month') for y in years]
    d = xr.concat(years, 'year').mean('year').coarsen(latitude=6, longitude=6, boundary='trim').median()
    d = d.interpolate_na('longitude', fill_value='extrapolate')
    d = d.sel(latitude=xr.DataArray(cases.lat.values, dims='case'), longitude=xr.DataArray(cases.lon.values, dims='case'),
              method='nearest').transpose('month', 'case')
    i, k = pd.DatetimeIndex(cases.time.values).month.values - 1, np.arange(cases.sizes['case'])
    return np.column_stack([d[f'Rrs_{b}'].values[i, k] for b in BANDS])


def factors(file, folder, grstbx, out, years=(2013, 2014, 2015)):
    spec = importlib.util.spec_from_file_location('brdf', grstbx)
    brdf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brdf)
    ds = xr.load_dataset(file)
    s = ds.isel(aerosol=0)
    rrs = s.Rrs_cci.transpose('case', 'cci_band').values
    model = s.brdf.transpose('case', 'cci_band').values
    chl = np.ravel(s.chl)[:, None]
    angle = [np.ravel(ds[k])[:, None] for k in ('sza', 'vza')]
    wl = np.array(BANDS, float)[None]
    morel = brdf.fq(wl, *angle, 180. - np.ravel(ds.azi)[:, None], chl) / brdf.fq(wl, 0., 0., 0., chl)
    sources = {'OC-CCI 2022 (OLCI)': rrs, 'MODIS+VIIRS 2013-2015': monthly_mean(years, folder, ds)}
    bidirectional = {'invRrs': model, 'Morel f/Q': morel, 'none': np.ones_like(model)}
    centre = ds.wl.transpose('case', 'band').values
    f = np.array([[[np.interp(centre[c], BANDS, (r * b / (rrs * model))[c]) for c in range(len(centre))]
                   for b in bidirectional.values()] for r in sources.values()])
    o = xr.Dataset({'factor': (('source', 'bidirectional', 'case', 'band'), f),
                    'rrs': (('source', 'case', 'cci_band'), np.stack(list(sources.values()))),
                    'brdf': (('bidirectional', 'case', 'cci_band'), np.stack(list(bidirectional.values())))},
                   coords=dict(source=list(sources), bidirectional=list(bidirectional), case=ds.case.values,
                               band=ds.band.values, cci_band=BANDS))
    o.to_netcdf(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['fetch', 'factors'])
    p.add_argument('--years', nargs='+', type=int, default=[2013, 2014, 2015])
    for name in ('months', 'cases', 'grstbx', 'out'):
        p.add_argument(f'--{name}')
    a = p.parse_args()
    fetch(a.years, a.months) if a.what == 'fetch' else factors(a.cases, a.months, a.grstbx, a.out, a.years)
