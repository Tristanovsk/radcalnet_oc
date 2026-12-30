'''
Water and aerosol data over the South Indian Ocean site (SIO_OPTIMUM_BIG), from the local archives:

- ``cci``: monthly OC-CCI v6 remote-sensing reflectance (fully normalized) and chlorophyll-a, averaged on a 0.5 deg
  grid over 24-30 S, 74-81 E (median, and standard deviation of the 4 km pixels);
- ``cams``: CAMS global forecasts at the site (27 S, 77 E), 3-hourly, at the days of a macro-pixel folder
  (extract_macropixels.py): spectral AOT, sea-salt and dust AOT, NO2 column. Monthly files until 2024, daily ones after;
- ``climatology``: the months of one year of the ``cci`` file given to other years, where OC-CCI is not available
  locally. The changes of the water from year to year are then ignored.

    python site_ancillary.py cci  --years 2022 --out site_cci.nc
    python site_ancillary.py cams --days /path/sample --out site_cams.nc
    python site_ancillary.py climatology --cci site_cci.nc --reference 2022 --years 2018 2019 --out site_cci_clim.nc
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
CAMS_DAY = '/data/cams/world/{0:%Y/%m/%d/%Y-%m-%d}-cams-global-atmospheric-composition-forecasts.nc'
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


def climatology(file, reference, years, out):
    ref = xr.load_dataset(file)
    ref = ref.isel(time=ref.time.dt.year.values == reference)
    if ref.sizes['time'] != 12:
        raise ValueError(f'{file}: {ref.sizes["time"]} months in {reference}, 12 expected')
    months = pd.DatetimeIndex(ref.time.values)
    ds = xr.concat([ref.assign_coords(time=[t.replace(year=y) for t in months]) for y in sorted(years)], 'time')
    ds.attrs['climatology'] = f'months of {reference} given to the years {sorted(years)}'
    ds.to_netcdf(out)


def cams_rows(file, days, names):
    '''CAMS at the site at 03 and 06 UTC of the days (the overpasses are at 03:10-05:00 UTC), for both layouts.'''
    rows = []
    with netCDF4.Dataset(file) as d:
        i, j = np.abs(d['latitude'][:] - SITE[0]).argmin(), np.abs(d['longitude'][:] - SITE[1]).argmin()
        old = 'time' in d.variables                     # until June 2024: one time axis
        if old:
            t = pd.Timestamp('1900-01-01') + pd.to_timedelta(d['time'][:].astype(float), 'h')
        else:                                           # reference time x forecast period
            valid = np.asarray(d['valid_time'][:]).astype('int64')
            period = np.asarray(d['forecast_period'][:])
        for day in days:
            for hour in (3, 6):
                time = day + pd.Timedelta(hour, 'h')
                if old:
                    k = np.flatnonzero(t == time)
                    index = (k[0],) if k.size else None
                else:
                    r, q = np.nonzero(valid == int(time.timestamp()))
                    k = np.argmin(period[q]) if r.size else None        # shortest forecast
                    index = (q[k], r[k]) if r.size else None
                if index is None:
                    print('missing', time, 'in', file, flush=True)
                    continue
                rows.append(dict(time=time, **{n: float(d[n][(*index, i, j)]) for n in names}))
    return rows


def cams(days, out):
    names = ['aod469', 'aod550', 'aod670', 'aod865', 'aod1240', 'ssaod550', 'duaod550', 'tcno2']
    stamps = sorted({pd.Timestamp(os.path.basename(f).split('_')[-1][:15]).normalize()
                     for f in glob.glob(os.path.join(days, '*.nc'))})
    rows = []
    for month, group in pd.Series(stamps).groupby(pd.Series(stamps).dt.to_period('M')):
        file = CAMS.format(month.to_timestamp())
        if os.path.exists(file):
            rows += cams_rows(file, group, names)
        else:
            for day in group:
                file = CAMS_DAY.format(day)
                if os.path.exists(file):
                    rows += cams_rows(file, [day], names)
                else:
                    print('missing', file, flush=True)
        print(month, len(group), 'days', flush=True)
    pd.DataFrame(rows).set_index('time').to_xarray().to_netcdf(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['cci', 'cams', 'climatology'])
    p.add_argument('--days')
    p.add_argument('--years', nargs='+', type=int, help='cci: years (default: all the local files)')
    p.add_argument('--cci', help='climatology: file written by cci')
    p.add_argument('--reference', type=int, default=2022, help='climatology: year of the months')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.what == 'cci':
        cci(a.out, a.years)
    elif a.what == 'cams':
        cams(a.days, a.out)
    else:
        climatology(a.cci, a.reference, a.years, a.out)
