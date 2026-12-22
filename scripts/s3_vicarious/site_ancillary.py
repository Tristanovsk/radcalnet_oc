'''
Water and aerosol data over the South Indian Ocean site (SIO_OPTIMUM_BIG), from the local archives:

- ``cci``: monthly OC-CCI v6 remote-sensing reflectance (fully normalized) and chlorophyll-a, averaged on a 0.5 deg
  grid over 24-30 S, 74-81 E (median, and standard deviation of the 4 km pixels);
- ``cams``: CAMS global forecasts at the site (27 S, 77 E), 3-hourly, at the days of a macro-pixel folder
  (extract_macropixels.py): spectral AOT, sea-salt and dust AOT, NO2 column.

    python site_ancillary.py cci  --years 2022 --out site_cci.nc
    python site_ancillary.py cams --days /path/sample --out site_cams.nc
'''
import argparse
import glob
import os

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

CCI = '/data/satellite/cci/ocean/ESACCI-OC-L3S-OC_PRODUCTS-MERGED-1M_MONTHLY_4km_GEO_PML_OCx_QAA-*-fv6.0.nc'
CAMS = '/data/cams/world/cams_forecast_{:%Y-%m}.nc'
LAT, LON = (-30., -24.), (74., 81.)
SITE = -27., 77.


def cci(out, years):
    # one file per month in a cache folder: restartable
    cache = out + '_months'
    os.makedirs(cache, exist_ok=True)
    months = []
    for file in sorted(glob.glob(CCI)):
        stamp = os.path.basename(file).split('-')[-2]
        if years and int(stamp[:4]) not in years:
            continue
        part = os.path.join(cache, f'{stamp}.nc')
        months.append(part)
        if os.path.exists(part):
            continue
        with xr.open_dataset(file) as ds:
            names = [f'Rrs_{b}' for b in (412, 443, 490, 510, 560, 665)] + ['chlor_a']
            ds = ds[names].sel(lat=slice(LAT[1], LAT[0]), lon=slice(*LON)).load()
            grid = ds.coarsen(lat=12, lon=12, boundary='trim')
            d = grid.median()
            for n in names:
                d[n + '_std'] = grid.std()[n]
            d.to_netcdf(part + '.tmp', engine='netcdf4')
            os.replace(part + '.tmp', part)
        print(os.path.basename(file), flush=True)
    xr.concat([xr.load_dataset(f) for f in months], 'time').to_netcdf(out)


def cams(days, out):
    names = ['aod469', 'aod550', 'aod670', 'aod865', 'aod1240', 'ssaod550', 'duaod550', 'tcno2']
    stamps = sorted({pd.Timestamp(os.path.basename(f).split('_')[-1][:15]).normalize()
                     for f in glob.glob(os.path.join(days, '*.nc'))})
    rows = []
    for month, group in pd.Series(stamps).groupby(pd.Series(stamps).dt.to_period('M')):
        file = CAMS.format(month.to_timestamp())
        if not os.path.exists(file):
            print('missing', file)
            continue
        with netCDF4.Dataset(file) as d:
            t = pd.Timestamp('1900-01-01') + pd.to_timedelta(d['time'][:].astype(float), 'h')
            i, j = np.abs(d['latitude'][:] - SITE[0]).argmin(), np.abs(d['longitude'][:] - SITE[1]).argmin()
            for day in group:
                for hour in (3, 6):         # the overpasses are at 03:10-05:00 UTC
                    k = np.flatnonzero(t == day + pd.Timedelta(hour, 'h'))
                    if k.size:
                        rows.append(dict(time=t[k[0]], **{n: float(d[n][k[0], i, j]) for n in names}))
        print(os.path.basename(file), flush=True)
    pd.DataFrame(rows).set_index('time').to_xarray().to_netcdf(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['cci', 'cams'])
    p.add_argument('--days')
    p.add_argument('--years', nargs='+', type=int, help='cci: years (default: all the local files)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    cci(a.out, a.years) if a.what == 'cci' else cams(a.days, a.out)
