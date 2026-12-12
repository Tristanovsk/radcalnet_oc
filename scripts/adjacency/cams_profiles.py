"""
Aerosol vertical profiles of CAMS at the RadCalNet water sites (ROADMAP task 33).

The SMART-G environment functions (``smartg_environment.py``) show that the land term at the platforms depends on
the share of the aerosol optical thickness above the boundary layer: 0.2-0.3e-3 at VEIT (865 nm, land 0.30) for
aerosol below 1-2 km, 0.5-0.8e-3 with the OPAC default profile (40 % of the AOT above 2 km) or dust at 3-5 km.
This script takes the profile from the CAMS global reanalysis EAC4 (Inness et al. 2019, ACP; 0.75 deg, 60 levels),
monthly means at 09 UTC (OLCI and MSI overpass: 08-10 UTC at the three sites), 2015-2024:

``download``  ADS: mass mixing ratios of the 11 aerosol tracers (sea salt 3 bins, dust 3 bins, organic matter and
              black carbon hydrophilic / hydrophobic, sulphate), relative humidity and geopotential on the 15
              pressure levels 1000-100 hPa; AOD(550) per species (needs ~/.cdsapirc for the ADS).
``profiles``  Extinction profile at 550 nm at the grid point nearest to each site (sea point). Per layer between
              two pressure levels, the dry mass of each tracer is q dp / g; hygroscopic tracers (sulphate,
              hydrophilic organic matter and black carbon, sea salt) grow with the relative humidity as
              f(RH) = ((1 - RH) / (1 - RH_ref)) ** -gamma (gamma 0.6 sulphate, 0.4 organic matter, 0.3 black carbon,
              0.5 sea salt; RH_ref 0 and, for sea salt whose mixing ratio is at 80 % in the IFS, 0.8; RH <= 0.95).
              The column of each species is then scaled to its CAMS AOD(550), so that the hygroscopic growth only
              shapes the profile (a dry profile is the bound). Written: climatology per site and month of the share
              of the AOT above 1, 2, 3 and 5 km, the height below which 50 / 90 % of the AOT lies, the species shares,
              and the extinction profile on the 0.1 km grid of SMART-G (normalised to 1).
``smartg``    SMART-G land term at the sites with the CAMS profile per month (prof_aer: extinction forced, phase
              matrix of OPAC WASO, the radcalnet_oc mixtures being 95 % WASO), AOT(550) the AERONET-OC monthly
              median of ``site_climatology.py`` (its tables climatology_<code>.csv copied to the output directory;
              converted from 500 nm with the 440-870 Angstrom exponent);
              views and land mask of ``smartg_environment.py``. Also the same months with the WASO profile of
              H = 2 km (scale of the profile alone).
``analyse``   Tables and figure: land term at 865 nm per site and month (land 0.30), against the boundary-layer
              and OPAC cases.

Usage::

    ~/anaconda3/envs/py12/bin/python cams_profiles.py download
    ~/anaconda3/envs/py12/bin/python cams_profiles.py profiles
    E=~/anaconda3/envs/smartg
    PATH=$E/bin:$PATH CUDA_HOME=$E SMARTG_DIR_AUXDATA=~/.cache/smartg_auxdata $E/bin/python cams_profiles.py smartg
    ~/anaconda3/envs/py12/bin/python cams_profiles.py analyse

Output: /data/radcalnet/studies/adjacency/cams.
"""
import os
import sys
import time
import warnings
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smartg_environment import (ODIR as ADJ_DIR, SITES, SITE_VIEWS, WLS, GRID, SAAS, SZAS,  # noqa: E402
                                sensor, smartg_run)

ODIR = os.path.join(ADJ_DIR, 'cams')
YEARS = [str(y) for y in range(2015, 2025)]
LEVELS = ['1000', '950', '925', '900', '850', '800', '700', '600', '500', '400', '300', '250', '200', '150', '100']
AREA = [47.5, 10.5, 41.5, 31.]            # N, W, S, E
#: tracer -> (ADS variable, species, growth exponent gamma, reference RH of the mixing ratio)
TRACERS = {
    'ss1': ('sea_salt_aerosol_0.03-0.5um_mixing_ratio', 'ss', 0.5, 0.8),
    'ss2': ('sea_salt_aerosol_0.5-5um_mixing_ratio', 'ss', 0.5, 0.8),
    'ss3': ('sea_salt_aerosol_5-20um_mixing_ratio', 'ss', 0.5, 0.8),
    'du1': ('dust_aerosol_0.03-0.55um_mixing_ratio', 'du', 0., 0.),
    'du2': ('dust_aerosol_0.55-0.9um_mixing_ratio', 'du', 0., 0.),
    'du3': ('dust_aerosol_0.9-20um_mixing_ratio', 'du', 0., 0.),
    'omphil': ('hydrophilic_organic_matter_aerosol_mixing_ratio', 'om', 0.4, 0.),
    'omphob': ('hydrophobic_organic_matter_aerosol_mixing_ratio', 'om', 0., 0.),
    'bcphil': ('hydrophilic_black_carbon_aerosol_mixing_ratio', 'bc', 0.3, 0.),
    'bcphob': ('hydrophobic_black_carbon_aerosol_mixing_ratio', 'bc', 0., 0.),
    'so4': ('sulphate_aerosol_mixing_ratio', 'su', 0.6, 0.),
}
#: species -> ADS AOD(550) variable
AODS = {'ss': 'sea_salt_aerosol_optical_depth_550nm', 'du': 'dust_aerosol_optical_depth_550nm',
        'om': 'organic_matter_aerosol_optical_depth_550nm', 'bc': 'black_carbon_aerosol_optical_depth_550nm',
        'su': 'sulphate_aerosol_optical_depth_550nm'}
G = 9.80665
HEIGHTS = (1., 2., 3., 5.)


def download():
    import cdsapi
    os.makedirs(ODIR, exist_ok=True)
    c = cdsapi.Client()
    common = dict(product_type=['monthly_mean_by_hour_of_day'], year=YEARS,
                  month=[f'{m:02d}' for m in range(1, 13)], time=['09:00'], area=AREA, data_format='netcdf_zip')
    reqs = {'pl': dict(common, variable=[v[0] for v in TRACERS.values()] + ['relative_humidity', 'geopotential'],
                       pressure_level=LEVELS),
            'sfc': dict(common, variable=list(AODS.values()) + ['total_aerosol_optical_depth_550nm'])}
    for name, req in reqs.items():
        target = os.path.join(ODIR, f'eac4_monthly_09utc_{name}.zip')
        if os.path.exists(target):
            print('exists', target)
            continue
        t0 = time.time()
        c.retrieve('cams-global-reanalysis-eac4-monthly', req, target)
        print(name, f'{os.path.getsize(target) / 1e6:.1f} MB, {time.time() - t0:.0f} s', flush=True)


def open_zip(name):
    import xarray as xr
    path = os.path.join(ODIR, f'eac4_monthly_09utc_{name}.zip')
    out = os.path.join(ODIR, name)
    with zipfile.ZipFile(path) as z:
        z.extractall(out)
    ds = xr.merge([xr.open_dataset(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f.endswith('.nc')],
                  compat='override')
    for t in ('valid_time', 'time', 'forecast_reference_time'):
        if t in ds.dims and t != 'time':
            ds = ds.rename({t: 'time'})
    return ds.squeeze(drop=True)


def profiles():
    import pandas as pd
    import xarray as xr
    pl, sfc = open_zip('pl'), open_zip('sfc')
    print(pl)
    print({v: pl[v].attrs.get('long_name') for v in pl.data_vars})
    print({v: sfc[v].attrs.get('long_name') for v in sfc.data_vars})
    lev = 'pressure_level' if 'pressure_level' in pl.dims else 'level'
    pl = pl.sortby(lev, ascending=False)                                   # surface first
    p = pl[lev].values.astype(float)                                       # hPa
    # GRIB short names: aermr01-11 in the order of TRACERS (checked against the long names), r, z
    names = {t: f'aermr{i + 1:02d}' for i, t in enumerate(TRACERS)}
    expect = ['sea salt aerosol (0.03', 'sea salt aerosol (0.5', 'sea salt aerosol (5', 'dust aerosol (0.03',
              'dust aerosol (0.55', 'dust aerosol (0.9', 'hydrophilic organic', 'hydrophobic organic',
              'hydrophilic black', 'hydrophobic black', 'sulphate']
    for (t, v), e in zip(names.items(), expect):
        assert pl[v].attrs['long_name'].lower().startswith(e), (t, v, pl[v].attrs['long_name'])
    rh_name, z_name = 'r', 'z'
    aod_names = {'ss': 'ssaod550', 'du': 'duaod550', 'om': 'omaod550', 'bc': 'bcaod550', 'su': 'suaod550'}
    aod_tot = 'aod550'
    # layer edges: the surface (1013.25 hPa, 0 km) and the mid-points between the levels; the top at 75 hPa
    p_edges = np.concatenate([[1013.25], 0.5 * (p[1:] + p[:-1]), [75.]])
    dp = 100. * (p_edges[:-1] - p_edges[1:])                                # Pa
    rows, prof_rows = [], []
    for code, (lat, lon) in SITES.items():
        a = pl.sel(latitude=lat, longitude=lon, method='nearest')
        b = sfc.sel(latitude=lat, longitude=lon, method='nearest')
        z = a[z_name].values / G / 1e3                                     # km, (time, level)
        rh = np.clip(a[rh_name].values / 100., 0., 0.95)
        z_edges = np.concatenate([np.zeros((z.shape[0], 1)), 0.5 * (z[:, 1:] + z[:, :-1]),
                                  (z[:, -1] + 0.5 * (z[:, -1] - z[:, -2]))[:, None]], axis=1)
        for variant in ('humid', 'dry'):
            ext = {}
            for t, (_, sp, gamma, rh_ref) in TRACERS.items():
                mass = a[names[t]].values * dp / G                          # kg m-2 per layer
                f = ((1 - rh) / (1 - rh_ref)) ** -gamma if (variant == 'humid' and gamma) else 1.
                ext[sp] = ext.get(sp, 0.) + mass * f
            dtau = 0.
            share_sp = {}
            for sp, e in ext.items():
                col = e.sum(1, keepdims=True)
                tau_sp = b[aod_names[sp]].values[:, None]
                d = np.where(col > 0, e / col, 0.) * tau_sp
                share_sp[sp] = tau_sp[:, 0]
                dtau = dtau + d
            tau = dtau.sum(1)
            cum_above = 1 - np.cumsum(dtau, 1) / tau[:, None]               # share above the top edge of each layer
            times = pd.to_datetime(a.time.values)
            for it, tt in enumerate(times):
                ze = z_edges[it]
                # share above height h: interpolate the cumulative share at the layer top edges (linear within)
                ca = np.concatenate([[1.], cum_above[it]])
                row = dict(code=code, variant=variant, time=tt, month=tt.month, aod550_cams=float(b[aod_tot].values[it]),
                           aod550_sum=tau[it], lat=float(a.latitude), lon=float(a.longitude))
                for h in HEIGHTS:
                    row[f'above_{h:g}km'] = float(np.interp(h, ze, ca))
                for q in (0.5, 0.9):
                    row[f'z{int(100 * q)}_km'] = float(np.interp(q, 1 - ca, ze))
                for sp in ext:
                    row[f'share_{sp}'] = share_sp[sp][it] / tau[it]
                rows.append(row)
                # extinction coefficient (km-1) on the SMART-G grid, normalised to a unit column
                k = dtau[it] / np.diff(ze)
                zg = GRID[::-1]                                             # BOA to TOA
                zmid = 0.5 * (zg[1:] + zg[:-1])
                kk = np.where(zmid <= ze[-1], k[np.clip(np.searchsorted(ze, zmid) - 1, 0, len(k) - 1)], 0.)
                dt = kk * np.diff(zg)
                dt /= dt.sum()
                prof_rows.append((code, variant, tt, dt))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ODIR, 'cams_profiles_monthly.csv'), index=False)
    clim = t.groupby(['code', 'variant', 'month']).median(numeric_only=True)
    clim.to_csv(os.path.join(ODIR, 'cams_profiles_climatology.csv'))
    cols = ['aod550_cams'] + [f'above_{h:g}km' for h in HEIGHTS] + ['z50_km', 'z90_km', 'share_du', 'share_ss',
                                                                    'share_su', 'share_om']
    with pd.option_context('display.width', 200):
        for variant in ('humid', 'dry'):
            print(f'\nCAMS EAC4 2015-2024, 09 UTC, {variant}: median per site and month')
            print(clim.xs(variant, level='variant')[cols].round(3).to_string())
            print(t[t.variant == variant].groupby('code')[cols].median().round(3).to_string())
    # climatological profiles per site and month (median of the normalised profiles over the years)
    codes, variants = list(SITES), ['humid', 'dry']
    arr = np.full((len(codes), len(variants), 12, len(GRID) - 1), np.nan)
    df = pd.DataFrame([(c, v, tt.month, dt) for c, v, tt, dt in prof_rows], columns=['code', 'variant', 'month', 'dt'])
    for (c, v, m), g in df.groupby(['code', 'variant', 'month']):
        x = np.median(np.stack(g.dt.values), 0)
        arr[codes.index(c), variants.index(v), m - 1] = x / x.sum()
    zg = GRID[::-1]
    ds = xr.Dataset({'dtau_norm': (('site', 'variant', 'month', 'z'), arr)},
                    coords={'site': codes, 'variant': variants, 'month': np.arange(1, 13),
                            'z': 0.5 * (zg[1:] + zg[:-1]), 'z_bottom': ('z', zg[:-1]), 'z_top': ('z', zg[1:])})
    ds.dtau_norm.attrs = dict(long_name='share of the AOT(550) per layer of the SMART-G grid (BOA to TOA)',
                              source='CAMS EAC4 monthly means at 09 UTC 2015-2024, median over the years')
    ds.to_netcdf(os.path.join(ODIR, 'cams_profiles.nc'))


def aeronet_aot550():
    """monthly median AOT(550) of the AERONET-OC sites, from the tables climatology_<code>.csv of
    ``scripts/radcalnet_products/site_climatology.py`` copied to ODIR"""
    import pandas as pd
    out = []
    for code in SITES:
        t = pd.read_csv(os.path.join(ODIR, f'climatology_{code}.csv'), index_col=0).iloc[:12]
        out.append(pd.DataFrame({'code': code, 'month': np.arange(1, 13),
                                 'aot550': (t.aot500_median * (550. / 500.) ** -t.ang_440_870_median).values}))
    return pd.concat(out).set_index(['code', 'month']).aot550


def make_atm_profile(dt_norm, aot550):
    """Atm1D with the WASO phase matrix and a forced extinction profile (dt_norm: BOA to TOA on GRID, sums to 1)"""
    from smartg.atmosphere import Atm1D, AerOPAC
    # WASO from 0 to 20 km (above the top of the CAMS levels): its phase matrix in every layer; spectral AOT and SSA from it
    comp = AerOPAC('waso', aot550, 550., h_mix_min=0., h_mix_max=20., z_mix=99.)
    base = Atm1D('afglms', comp=[comp], grid=GRID)
    pro = base.calc(WLS)
    tau_wl = pro['OD_p'].values[:, -1]                                     # total AOT per wavelength
    ssa = pro['ssa_p_atm'].values.copy()
    prof = np.concatenate([[0.], dt_norm[::-1]])                            # TOA to BOA, first level = top
    dtau = tau_wl[:, None] * prof[None, :]
    ssa[:] = np.nanmedian(np.where(pro['OD_p'].values > 0, ssa, np.nan), axis=1)[:, None]
    return Atm1D('afglms', comp=[comp], grid=GRID, prof_aer=(dtau.astype('float32'), ssa.astype('float32')))


def run_smartg():
    import xarray as xr
    from smartg.smartg import Smartg
    from smartg.surface import Environment
    from smartg.albedo import AlbedoCst, AlbedoMap
    warnings.simplefilter('ignore')
    prof = xr.open_dataset(os.path.join(ODIR, 'cams_profiles.nc'))
    aot = aeronet_aot550()
    mask = np.load(os.path.join(ADJ_DIR, 'land_mask.npz'))
    upper = np.append(mask['edges'], 1e6)
    S = Smartg(back=True, double=True)
    views = list(SITE_VIEWS)
    variants = ['cams', 'waso_H2']
    months = np.arange(1, 13)
    out = np.full((len(SITES), len(variants), 12, len(views), len(WLS), len(SAAS), len(SZAS)), np.nan)
    ref = np.full_like(out, np.nan)
    tau_out = np.full((len(SITES), 12, len(WLS)), np.nan)
    zg = GRID[::-1]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    h2 = np.where(zmid < 2., np.diff(zg), 0.)
    h2 /= h2.sum()
    t0 = time.time()
    for s, code in enumerate(SITES):
        land = mask[code]
        ai = np.full((land.shape[0] + 2, land.shape[1] + 2), -1, dtype=np.int32)
        ai[1:-1, 1:-1][land] = 0
        amap = AlbedoMap(ai, upper, upper.copy(), [AlbedoCst(1.), AlbedoCst(0.)])
        for m in months:
            a550 = float(aot.loc[(code, m)])
            for iv, variant in enumerate(variants):
                dt = prof.dtau_norm.sel(site=code, variant='humid', month=m).values if variant == 'cams' else h2
                atm = make_atm_profile(dt, a550)
                if variant == 'cams':
                    tau_out[s, m - 1] = atm.calc(WLS)['OD_p'].values[:, -1]
                for j, v in enumerate(views):
                    sen = sensor(*SITE_VIEWS[v])
                    ref[s, iv, m - 1, j] = smartg_run(S, atm, Environment(env=1, env_size=1e5, alb=AlbedoCst(1.)), sen)
                    out[s, iv, m - 1, j] = smartg_run(S, atm, Environment(env=5, x0=0., y0=0., alb=amap), sen)
                d = out[s, iv, m - 1, :, 2, :, 1] - ref[s, iv, m - 1, :, 2, :, 1]
                print(f'{code} {m:2d} {variant:8s} AOT550 {a550:.3f}: dR(865, sza 40, land 1) '
                      f'{" ".join(f"{x:.5f}" for x in d.mean(1))}, {time.time() - t0:.0f} s', flush=True)
    ds = xr.Dataset({'I': (('site', 'profile', 'month', 'view', 'wl', 'saa', 'sza'), out),
                     'I_sea': (('site', 'profile', 'month', 'view', 'wl', 'saa', 'sza'), ref),
                     'aot': (('site', 'month', 'wl'), tau_out)},
                    coords={'site': list(SITES), 'profile': variants, 'month': months, 'view': views, 'wl': WLS,
                            'saa': SAAS, 'sza': SZAS})
    ds.attrs = dict(code='SMART-G backward, env=5 land albedo 1, black sea; aerosol: OPAC WASO phase matrix and '
                         'spectral AOT/SSA, extinction profile forced (CAMS EAC4 09 UTC monthly climatology or '
                         'uniform 0-2 km), AOT(550) AERONET-OC monthly median', views=str(SITE_VIEWS))
    ds.to_netcdf(os.path.join(ODIR, 'smartg_sites_cams.nc'))


def analyse():
    import pandas as pd
    import xarray as xr
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = xr.open_dataset(os.path.join(ODIR, 'smartg_sites_cams.nc'))
    clim = pd.read_csv(os.path.join(ODIR, 'cams_profiles_climatology.csv'))
    clim = clim[clim.variant == 'humid'].set_index(['code', 'month'])
    aot = aeronet_aot550()
    d = 1e3 * 0.30 * (st.I - st.I_sea)                                     # land 0.30, 1e-3 (first order in rho)
    rows = []
    for code in st.site.values:
        for m in st.month.values:
            r = dict(code=code, month=int(m), aot550=float(aot.loc[(code, int(m))]),
                     above_1km=clim.loc[(code, m), 'above_1km'], above_2km=clim.loc[(code, m), 'above_2km'],
                     z90_km=clim.loc[(code, m), 'z90_km'])
            for prof in st.profile.values:
                for v in st.view.values:
                    for wl in (443., 865.):
                        r[f'{prof}_{v}_{wl:.0f}'] = float(d.sel(site=code, profile=prof, month=m, view=v, wl=wl,
                                                                 sza=40.).mean('saa'))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ODIR, 'land_term_cams_monthly.csv'), index=False)
    with pd.option_context('display.width', 250):
        cols = ['code', 'month', 'aot550', 'above_1km', 'above_2km', 'z90_km'] + \
               [f'{p}_{v}_865' for p in st.profile.values for v in st.view.values]
        print('Land term at 865 nm (1e-3, land 0.30, SZA 40, mean over the sun azimuths)')
        print(t[cols].round(3).to_string(index=False))
        print('\nYear: median and range of the months')
        print(t.groupby('code')[cols[2:]].agg(['median', 'min', 'max']).round(3).T.to_string())
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, code in zip(axs, st.site.values):
        x = t[t.code == code]
        for i, v in enumerate(st.view.values):
            ax.plot(x.month, x[f'cams_{v}_865'], '-o', color=f'C{i}', label=f'CAMS profile, {v}')
            ax.plot(x.month, x[f'waso_H2_{v}_865'], '--', color=f'C{i}', label=f'0-2 km, {v}')
        ax.set_title(code); ax.set_xlabel('month')
    axs[0].set_ylabel('land term at 865 nm (1e-3), land 0.30')
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ODIR, 'land_term_cams_865.png'), dpi=130)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    {'download': download, 'profiles': profiles, 'smartg': run_smartg, 'analyse': analyse}.get(
        what, lambda: sys.exit(__doc__))()
