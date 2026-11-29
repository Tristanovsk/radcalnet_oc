'''
MSI B10 (1375 nm) path reflectance of dark water in SOS-ABS for the six standard gas profiles (ROADMAP task 14).

The clear-sky L1C B10 of the VEIT matchups has a floor of about 0.5e-3 that hardly depends on the water vapour
(0.70e-3 below 10 kg m-2, 0.50e-3 above 25 kg m-2), while SOS-ABS with the mid-latitude summer profile of the
coupling sets gives 0.14-0.24e-3 at 2 g cm-2 and falls by a factor of 8 from 0.5 to 2 g cm-2
(``fullrange_v5.py``). In the saturated core the signal is the scattering above the water vapour, so it depends on
the vertical distribution of the water vapour for the same column: this script tests whether another standard
profile (drier upper troposphere) reaches the observed floor.

Runs: the CKD intervals of the v3 and v5 sets within 1320-1430 nm (``/data/sos_abs_coupling/{v3,v5}/abs.nc``),
gas profiles 1-6 of SOS-ABS (-AP.AbsProfile.Type: 1 tropical, 2 mid-latitude summer, 3 mid-latitude winter,
4 subarctic summer, 5 subarctic winter, 6 US standard 1962), water vapour 1, 2, 3 g cm-2 (the column is rescaled,
the profile shape kept), AOT(550) 0.05 and 0.15 (WMO maritime, scale height 2 km), sun zenith angle 40 deg, black
sea surface (albedo 0, wind 5 m s-1): the settings of the v3 / v5 sets otherwise (``make_luts.py``).

Band reflectance: R = I_up / mu_s (SOS-ABS stores pi L / E0), weighted by the MSI B10 spectral response of the L1C
subsets (tile 32TQR), the TSIS-1 solar irradiance and the spacing of the sampled intervals (the skipped cores of v5,
one interval out of two, are represented by their neighbours), at the viewing zenith angles below 12 deg (median over
the azimuths). Check: profile 2 against the same computation on the v5 set.

Results of 28 November 2026 (sza 40 deg, vza < 12 deg): mid-latitude summer 0.82 / 0.69 / 0.64e-3 at 1 / 2 / 3 g cm-2
(AOT 0.05), 1.18 / 0.94 / 0.83e-3 (AOT 0.15); the six profiles stay within about +/-10 % of it (subarctic winter
0.61, tropical 0.75e-3 at 2 g cm-2, AOT 0.05). The profile is not what separates the simulation (0.26e-3 with the v5
table, check_fullrange_s2.py) from the L1C (0.50e-3): SOS-ABS itself is at or above the observation.

Usage:
    python b10_profiles.py [--run] [--workers 16]      # --run makes the SOS-ABS runs (about 20 min), else reads them
'''
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.environ.setdefault('SOS_ABS_ROOT', '/DATA/git/vrtc/RadiativeTransferCode-SOS')
DATA = os.environ.get('SOS_ABS_DATA', '/data/sos_abs_coupling')
OUT = os.path.join(DATA, 'b10_profiles')
CACHE = os.path.join(DATA, 'cache')
PROFILES = {1: 'tropical', 2: 'mid-latitude summer', 3: 'mid-latitude winter', 4: 'subarctic summer',
            5: 'subarctic winter', 6: 'US standard 1962'}
H2O = [1.0, 2.0, 3.0]
AOT = [0.05, 0.15]
SZA = 40.
BASE = {'-ANG.Rad.NbGauss': 24, '-ANG.Aer.NbGauss': 40, '-SOS.View.Dphi': 5, '-SOS.OutputAlt': -1.0,
        '-SOS.Ipolar': 0, '-AP.Psurf': 1013., '-AP.HR': 8.0, '-AP.AerProfile.Type': 1, '-AP.AerHS.HA': 2.0,
        '-AER.Model': 1, '-AER.WMO.Model': 2, '-AER.Waref': 0.55, '-SURF.Type': 1, '-SURF.Ind': 1.33,
        '-SURF.Glitter.Wind': 5.0, '-SURF.Alb': 0.0, '-AP.SpectralResol': 5.0, '-SOS.AbsModeCKD': 1,
        '-ANG.Thetas': SZA}


def wavelengths():
    '''CKD wavelengths (um) of the v3 and v5 sets within 1320-1430 nm.'''
    wl = []
    for s in ('v3', 'v5'):
        with xr.open_dataset(os.path.join(DATA, s, 'abs.nc')) as ds:
            w = ds.wl.values
        wl.append(w[(w > 1.320) & (w < 1.430)])
    return np.unique(np.concatenate(wl))


_SRF = None


def b10_response():
    '''MSI B10 spectral response (wl_hr, nm) of the L1C subsets of tile 32TQR.'''
    global _SRF
    if _SRF is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's2_toa_matchup'))
        import s2_toa_matchup as m
        with xr.open_dataset(m.s2_inventory('32TQR').path.iloc[-1]) as s:
            _SRF = s.SRF.sel(wl=1375).load()
    return _SRF


def band(ds, sza=SZA):
    '''B10 band reflectance (dims other than wl, vza, azi kept), viewing zenith angles below 12 deg.'''
    from radcalnet_oc import SolarIrradiance
    wl = ds.wl.values * 1e3
    edges = np.concatenate([[wl[0] - (wl[1] - wl[0]) / 2], (wl[1:] + wl[:-1]) / 2, [wl[-1] + (wl[-1] - wl[-2]) / 2]])
    w = b10_response().interp(wl_hr=wl).fillna(0).values * SolarIrradiance().tsis.interp(wl=wl).values * np.diff(edges)
    w = xr.DataArray(w / w.sum(), coords={'wl': ds.wl}, dims='wl')
    r = ds.I_up.sel(vza=ds.vza[ds.vza < 12]) / np.cos(np.radians(sza))
    return xr.dot(r, w, dim='wl').median(('vza', 'azi'))


def run(workers):
    try:
        import sosabs
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, 'python'))
        import sosabs
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, 'abs.nc')
    if os.path.exists(out):
        print('exists:', out)
        return
    grid = {'-SOS_Main.Wa': wavelengths(), '-AP.AbsProfile.Type': list(PROFILES), '-AP.H2O': H2O, '-AER.AOTref': AOT}
    n = int(np.prod([len(v) for v in grid.values()]))
    print(f'{n} runs, {workers} workers -> {out}', flush=True)
    sosabs.build_lut(grid=grid, fixed=BASE, outfile=out, n_workers=workers, cache_dir=CACHE, verbose=False)


def analyse():
    ds = xr.open_dataset(os.path.join(OUT, 'abs.nc'))
    prof = [d for d in ds.I_up.dims if d not in ('wl', 'h2o', 'aot_ref', 'vza', 'azi')]
    print('dimensions:', dict(ds.I_up.sizes), '| profile dimension:', prof)
    b = band(ds) * 1e3
    tab = b.to_dataframe(name='B10_1e3').reset_index()
    pcol = prof[0] if prof else None
    if pcol:
        tab['profile'] = tab[pcol].astype(int).map(PROFILES)
    print('\nMSI B10 path reflectance of dark water, SOS-ABS, sza 40 deg, vza < 12 deg (1e-3):')
    print(tab.pivot_table(index=['profile'], columns=['aot_ref', 'h2o'], values='B10_1e3').round(3).to_string())
    # check against the v5 set (mid-latitude summer), same band computation, sza 40 deg
    with xr.open_dataset(os.path.join(DATA, 'v5', 'abs.nc')) as v5:
        v = v5.sel(sza=SZA, albedo=0.0)
        v = v.sel(wl=v.wl[(v.wl > 1.320) & (v.wl < 1.430)]).load()
    sub = ds.sel(wl=ds.wl[np.isin(np.round(ds.wl.values, 6), np.round(v.wl.values, 6))])
    if pcol:
        sub = sub.sel({pcol: 2})
    print('\ncheck, mid-latitude summer, 2 g cm-2, v5 wavelengths only (1e-3): this run | v5 set')
    for aot in AOT:
        a = float(band(sub.sel(aot_ref=aot, h2o=2.0)) * 1e3)
        c = float(band(v.sel(aot_ref=aot, h2o=2.0)) * 1e3)
        print(f'  AOT {aot}: {a:.3f} | {c:.3f}')
    tab.to_csv(os.path.join(OUT, 'b10_profiles.csv'), index=False)
    print('\nwritten', os.path.join(OUT, 'b10_profiles.csv'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='store_true')
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()
    if a.run:
        run(a.workers)
    analyse()
