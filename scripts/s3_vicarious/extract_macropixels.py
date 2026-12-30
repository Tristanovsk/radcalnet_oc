'''
Macro-pixels of clear ocean from the OLCI datacubes of the South Indian Ocean site (SIO_OPTIMUM_BIG).

Each datacube (one overpass, reduced resolution, 1.2 km) is cut into macro-pixels of ``--size`` x ``--size`` pixels.
A macro-pixel is kept when it, and a margin of ``--margin`` pixels around it, has no bright, invalid, land,
straylight or saturated pixel, and its reflectance at 865 nm is uniform. No threshold is applied on the
reflectance, the aerosols, the glint or the angles: these selections belong to the analysis, and the counts lost at
each step are written in the attributes. For each macro-pixel: mean and standard deviation of the reflectance

    rho = pi L / (F0 cos(sza)),   F0 = solar_flux of the detector of each pixel (seasonally corrected)

the detector-level central wavelength and width (the smile), the angles and the ECMWF fields.

    python extract_macropixels.py --years 2022 --per-month 5 --out /path/sample       # stratified sample
    python extract_macropixels.py --years 2018 2019 --out /path/full                  # all the days

One small NetCDF per overpass, existing files are skipped (restartable). Reads one file at a time: /data is a
spinning disk.
'''
import argparse
import glob
import os
import time

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

ROOT = '/data/satellite/sentinel3/vicalops/OLCI_A'
VETO = ['land', 'coastline', 'fresh_inland_water', 'bright', 'straylight_risk', 'invalid', 'cosmetic',
        'saturated', 'partially_saturated']


def blocks(a, n):
    '''(..., rows, columns) -> (..., block rows, block columns, n * n)'''
    r, c = a.shape[-2] // n, a.shape[-1] // n
    a = a[..., :r * n, :c * n].reshape(*a.shape[:-2], r, n, c, n)
    return np.moveaxis(a, -3, -2).reshape(*a.shape[:-4], r, c, n * n)


def extract(file, size, margin, max_cv):
    with xr.open_dataset(file) as ds:
        flags = ds.quality_flags
        masks = dict(zip(flags.attrs['flag_meanings'].split(), np.atleast_1d(flags.attrs['flag_masks'])))
        raw = np.nan_to_num(flags.values).astype('uint64')
        det = ds.detector_index.values
        nodata = ~np.isfinite(det) | ~np.isfinite(ds.SZA.values)
        veto = np.zeros(raw.shape, bool)
        for name in VETO:
            veto |= (raw & np.uint64(masks[name])) != 0
        veto |= nodata
        free = blocks(~binary_dilation(veto, iterations=margin), size).all(-1)
        counts = dict(n_blocks=int(blocks(~nodata, size).all(-1).sum()), n_unflagged=int(free.sum()))
        attrs = dict(counts, file=os.path.basename(file), start_time=ds.attrs['start_time'],
                     original_product=ds.attrs['original_product'],
                     processing_baseline=ds.attrs['processing_baseline'], size=size, margin=margin, max_cv=max_cv,
                     flags_removed=' '.join(VETO))
        if not free.any():
            return xr.Dataset(attrs=dict(attrs, n_uniform=0))

        d = np.where(nodata, 0, det).astype(int)
        mu0 = np.cos(np.radians(ds.SZA.values))
        F0, wl0, fwhm = (ds[v].values for v in ('solar_flux', 'lambda0', 'FWHM'))
        radiance = ds.radiance.values

        def pick(a):
            return blocks(a, size)[..., free, :]

        rho = np.stack([pick(np.pi * radiance[b] / (F0[b][d] * mu0)) for b in range(radiance.shape[0])])
        mean, std = rho.mean(-1), rho.std(-1)
        b865 = int(np.abs(ds.lambda0_mean.values - 865).argmin())
        keep = std[b865] / mean[b865] < max_cv
        attrs['n_uniform'] = int(keep.sum())
        out = xr.Dataset(coords={'band': np.arange(1, 22)}, attrs=attrs)
        out['rho'] = ('band', 'pixel'), mean[:, keep].astype('f4')
        out['rho_std'] = ('band', 'pixel'), std[:, keep].astype('f4')
        for name, lut in (('wl', wl0), ('fwhm', fwhm)):
            out[name] = ('band', 'pixel'), np.stack([pick(lut[b][d]).mean(-1) for b in range(21)])[:, keep].astype('f4')
        # the azimuths are averaged through their relative azimuth, which does not wrap in the site
        raa = np.abs(180 - (ds.SAA.values - ds.OAA.values) % 360)
        wind = ds.horizontal_wind.values
        fields = dict(sza=ds.SZA.values, vza=ds.OZA.values, azi=raa, lat=ds.latitude.values, lon=ds.longitude.values,
                      detector=det, pressure=ds.sea_level_pressure.values, tco3=ds.total_ozone.values,
                      tcwv=ds.total_columnar_water_vapour.values, humidity=ds.humidity.values,
                      wind=np.hypot(wind[..., 0], wind[..., 1]),
                      glint_flag=((raw & np.uint64(masks['sun-glint_risk'])) != 0).astype(float))
        for name, a in fields.items():
            out[name] = 'pixel', pick(a).mean(-1)[keep].astype('f4')
        # azimuth convention of radcalnet_oc: 0 deg = towards the sunglint
        out.azi.attrs['convention'] = '0 deg: sunglint side, 180 deg: backscattering (radcalnet_oc)'
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=ROOT)
    p.add_argument('--out', required=True)
    p.add_argument('--years', nargs='+', type=int, required=True)
    p.add_argument('--per-month', type=int, help='evenly spaced days per month (default: all)')
    p.add_argument('--size', type=int, default=5)
    p.add_argument('--margin', type=int, default=3)
    p.add_argument('--max-cv', type=float, default=0.05)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for year in a.years:
        for month in sorted(os.listdir(os.path.join(a.root, str(year)))):
            days = sorted(os.listdir(os.path.join(a.root, str(year), month)))
            if a.per_month and len(days) > a.per_month:
                days = [days[i] for i in np.linspace(0, len(days) - 1, a.per_month).round().astype(int)]
            for day in days:
                for file in sorted(glob.glob(os.path.join(a.root, str(year), month, day, '*.nc'))):
                    out = os.path.join(a.out, os.path.basename(file).replace('Datacube', 'macropixels'))
                    if os.path.exists(out):
                        continue
                    t = time.time()
                    try:
                        ds = extract(file, a.size, a.margin, a.max_cv)
                    except (OSError, KeyError, ValueError) as error:
                        print(f'FAILED {file}: {error!r}', flush=True)
                        continue
                    ds.to_netcdf(out + '.tmp', engine='netcdf4')
                    os.replace(out + '.tmp', out)
                    print(f'{os.path.basename(file)} blocks {ds.attrs["n_blocks"]} unflagged '
                          f'{ds.attrs["n_unflagged"]} uniform {ds.attrs["n_uniform"]} {time.time() - t:.1f} s',
                          flush=True)


if __name__ == '__main__':
    main()
