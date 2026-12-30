'''
TOA simulation of the clear macro-pixels of the South Indian Ocean site (extract_macropixels.py) in the OLCI bands.

The macro-pixels of an overpass are grouped by camera and by classes of 5 deg of viewing zenith angle; a *case* is the
mean of the darkest quarter of a group at 865 nm (least aerosol and cloud contamination), with its own geometry,
surface pressure, wind, gas columns and detector-level band centres. Only cases inside the look-up tables (VZA < 48.9
deg) and far from the glint are simulated.

Each case is simulated by radcalnet_oc.Process at several AOT(550), for each aerosol model. The terms are saved
separately in the bands, as reflectances weighted by the solar irradiance: path reflectance (``Ratm``), water-leaving
term (``Rwater``, proportional to Rrs), direct sunglint (``Rglint``) and whitecaps (``Rwhitecaps``). The analysis
(notebook) chooses the AOT and scales the terms without a new simulation.

Rrs: monthly OC-CCI spectrum of the nearest 0.5 deg cell (site_ancillary.py), with the spectral shape between the
bands and the dependence on the geometry of the clear-water model of invRrs (tutorial clear_waters).

    python simulate_cases.py --pixels DIR --cci site_cci.nc --cams site_cams.nc --cache DIR --out cases.nc --jobs 4
'''
import argparse
import glob
import logging
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

AOTS = np.array([0., 0.03, 0.08, 0.16])
# proportions of ARCT, COAV, DESE, MACL, URBA, WASO (order of radcalnet_oc)
AEROSOLS = {'cams_mixture': [0., 0., 0., 0.65, 0., 0.35],       # fits the median CAMS AOT spectrum of the site in 2 %
            'maritime_clean': [0., 0., 0., 1., 0., 0.],         # flattest AOT spectrum (Angstrom exponent 0.2)
            'package_default': [0., 0.5, 0., 0.5, 0., 0.]}      # continental average and maritime clean
CCI_BANDS = [412, 443, 490, 510, 560, 665]
MAX_VZA, MAX_SZA, MIN_GLINT_ANGLE, MIN_CELLS = 48., 70., 35., 4


def make_cases(folder):
    from radcalnet_oc import coxmunk
    cases = []
    for file in sorted(glob.glob(os.path.join(folder, '*.nc'))):
        d = xr.load_dataset(file)
        if not d.sizes.get('pixel'):
            continue
        time = pd.Timestamp(d.attrs['start_time']).tz_localize(None)
        d['glint_angle'] = 'pixel', coxmunk.glint_angle(d.sza.values, d.vza.values, d.azi.values)
        d['camera'] = 'pixel', (d.detector.values // 740).astype(int) + 1
        d = d.isel(pixel=np.flatnonzero((d.vza < MAX_VZA) & (d.sza < MAX_SZA) & (d.glint_angle > MIN_GLINT_ANGLE)))
        key = d.camera.values * 100 + (d.vza.values // 5).astype(int)
        for k in np.unique(key):
            g = d.isel(pixel=np.flatnonzero(key == k))
            r = g.rho.sel(band=17).values
            g = g.isel(pixel=np.flatnonzero(r <= np.quantile(r, 0.25)))
            if g.sizes['pixel'] < MIN_CELLS:
                continue
            c = g.mean('pixel')
            c['rho_sd'] = g.rho.std('pixel')
            c['n'] = g.sizes['pixel']
            c['time'] = np.datetime64(time, 'ns')
            c['case'] = f'{time:%Y%m%dT%H%M}_c{k // 100}_v{(k % 100) * 5:02d}'
            cases.append(c)
    return xr.concat(cases, 'case').set_coords('case')


_water = {}


def rrs_spectrum(case, cci, wl=np.arange(350., 751., 2.)):
    '''Rrs at the geometry of the case; the CCI spectrum is normalized (nadir view, sun at zenith).'''
    from invRrs import inverse, utils
    if not _water:
        _water['phy'] = utils.data().load_iop_phyto('Ciotti2002_Sf03')
    cell = cci.sel(time=np.datetime64(pd.Timestamp(case.time.values).strftime('%Y-%m-01')), method='nearest')
    if abs(cell.time.values - case.time.values) > np.timedelta64(45, 'D'):
        raise ValueError(f'no OC-CCI month for {case.time.values}')
    cell = cell.interpolate_na('lon', fill_value='extrapolate').sel(lat=float(case.lat), lon=float(case.lon),
                                                                    method='nearest')
    chl = float(cell.chlor_a)

    def model(sza, vza, azi):
        m = inverse.TwoModesSi(*_water['phy'], sza=sza, wl_=wl, level=1, iop_var='bssa', model='poly2_fd')
        m.set_coef(sza=sza, vza=vza, azi=azi)
        # clear-water type of the invRrs tutorial: a_bg(440) = 0.03 chl^0.4, bbp(442) = 0.0063 chl^0.74
        one = np.array([442.])
        m1 = inverse.TwoModesSi(*_water['phy'], sza=sza, wl_=one, level=1, iop_var='bssa', model='poly2_fd',
                                water_term=False, raman=False)
        m1.set_coef(sza=sza, vza=vza, azi=azi)
        unit = float(m1.forward_model([0, 0, 0.015, 1., 0.9, 1.05, 0., 0.], output='iops')[1][0])
        load = max(0.0063 * chl ** 0.74 - float(_water['phy'][1].interp(wl=442)) * chl, 0) / unit
        return np.asarray(m.forward_model([chl, 0.03 * chl ** 0.4, 0.015, load, 0.9, 1.05, 0., 0.], output='Rrs'))

    nadir = model(0., 0., 0.)
    # same convention of the relative azimuth in invRrs and radcalnet_oc (0 deg: sunglint side)
    geo = model(min(float(case.sza), 60.), float(case.vza), float(case.azi))
    cci_rrs = np.array([float(cell[f'Rrs_{b}']) for b in CCI_BANDS])
    factor = np.interp(wl, CCI_BANDS, cci_rrs / np.interp(CCI_BANDS, wl, nadir))
    return xr.DataArray(geo * factor, coords={'wl': wl}, dims='wl'), chl, cci_rrs, np.interp(CCI_BANDS, wl, geo / nadir)


def simulate(case, cci, cams, aerosol, cache):
    file = os.path.join(cache, f'{case.case.item()}_{aerosol}.nc')
    if os.path.exists(file):
        return xr.load_dataset(file)
    warnings.simplefilter('ignore')
    import radcalnet_oc as radoc
    logging.getLogger('radcalnet_oc').setLevel(logging.ERROR)
    rrs, chl, cci_rrs, brdf = rrs_spectrum(case, cci)
    n = len(AOTS)
    ds = xr.Dataset(coords={'time': np.arange(n), 'wl': rrs.wl})
    aer = cams.sel(time=case.time, method='nearest')
    values = dict(sza=case.sza, pressure=case.pressure, tcwv=case.tcwv, tco3=case.tco3, tcno2=aer.tcno2,
                  wind=case.wind, aot865=np.nan, ang_exp=np.nan)
    for name, v in values.items():
        ds[name] = 'time', np.full(n, float(v))
    ds['day_of_year'] = 'time', np.full(n, pd.Timestamp(case.time.values).dayofyear)
    ds['aot550'] = 'time', AOTS
    ds['Rrs'] = ('time', 'wl'), np.tile(rrs.values, (n, 1))
    vza, azi = float(case.vza), float(case.azi)
    p = radoc.Process(ds, vza=xr.DataArray([vza], coords={'vza': [vza]}, dims='vza'),
                      azi=xr.DataArray([azi], coords={'azi': [azi]}, dims='azi'))
    p.execute(aerosol_combination=AEROSOLS[aerosol], sunglint='cm_iso_mix', whitecaps='dierssen2019')
    db = p.radcalnet_db
    wl = db.wl.values
    k = (wl > 380) & (wl < 1060)
    F0 = np.asarray(p.F0)[k]
    spectral = radoc.lut.Spectral(central_wl=case.wl.values.astype(float), fwhm=case.fwhm.values.astype(float))
    # super-Gaussian responses at the detector-level centre and width, weighted by the solar irradiance
    S = spectral.responses(wl[k], expon=3, threshold=1e-4).T * np.gradient(wl[k]) * F0
    S /= S.sum(1, keepdims=True)
    terms = {'Ratm': db.Ratm, 'Rwater': db.Rtoa - db.Ratm, 'Rglint': db.Rglint, 'Rwhitecaps': db.Rwhitecaps,
             'Rglint_unc': db.Rglint_unc}
    out = xr.Dataset({name: (('aot', 'band'), v.transpose('time', 'wl').values[:, k] @ S.T)
                      for name, v in terms.items()}, coords={'aot': AOTS, 'band': case.band.values})
    out['Rrs'] = 'cci_band', np.interp(CCI_BANDS, rrs.wl, rrs)
    out['Rrs_cci'], out['brdf'] = ('cci_band', cci_rrs), ('cci_band', brdf)
    out['cci_band'] = CCI_BANDS
    out['chl'], out['aot550_cams'], out['aot865_cams'] = chl, float(aer.aod550), float(aer.aod865)
    tau_r, tau_a = p.optical_thickness()
    out['aot865_model'] = 'aot', tau_a.sel(wl=865, method='nearest').values
    out['glint_angle'] = float(np.ravel(db.glint_angle)[0])
    out.attrs.update({a: str(v) for a, v in db.attrs.items()}, aerosol=aerosol)
    out.to_netcdf(file + '.tmp', engine='netcdf4')
    os.replace(file + '.tmp', file)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('pixels', 'cci', 'cams', 'cache', 'out'):
        p.add_argument(f'--{name}', required=True)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    cases, cci, cams = make_cases(a.pixels), xr.load_dataset(a.cci), xr.load_dataset(a.cams)
    if a.limit:
        cases = cases.isel(case=slice(a.limit))
    print(cases.sizes['case'], 'cases,', len(np.unique(cases.time)), 'overpasses', flush=True)
    names = list(AEROSOLS)
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(simulate)(cases.isel(case=i), cci, cams, name, a.cache)
                                             for i in range(cases.sizes['case']) for name in names)
    n = len(names)
    sims = xr.concat([xr.concat(res[i * n:(i + 1) * n], pd.Index(names, name='aerosol'), combine_attrs='drop_conflicts')
                      for i in range(cases.sizes['case'])], 'case', combine_attrs='drop_conflicts')
    out = xr.merge([cases.rename(rho='rho_olci').drop_vars('glint_angle'), sims.assign_coords(case=cases.case)])
    out.attrs.update(sims.attrs)
    out.to_netcdf(a.out)


if __name__ == '__main__':
    main()
