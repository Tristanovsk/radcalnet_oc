"""
Environment functions of the adjacency effect with SMART-G (ROADMAP task 33).

The TOA LUT of radcalnet_oc assumes an infinite uniform sea. Land within the reach of the atmospheric point-spread
function adds dR_env (6S form: T(theta_s) t_d(theta_v) (<rho> - rho_t) / (1 - S <rho>)). Its size at the platforms
(13-29 km from the coast) depends on how far the scattered light of the land reaches, which the 6S environment
functions fix for a nadir view and one aerosol profile (aerosol term within about 4 km). This script computes the
reference with the backward Monte Carlo code SMART-G (Ramon et al. 2019, JQSRT; GPU):

``radial``  Cumulative environment fraction E(R): a black disk of sea of radius R around the target, Lambertian
            land of albedo 1 outside; E(R) = [I(R) - I(inf)] / [I(R0) - I(inf)] is the share of the environment
            signal coming from beyond R (R0 = 1 m: all the environment). Absolute dR(R) = I(R) - I(inf) too.
            Cases: Rayleigh only; water-soluble aerosol (WASO, 95 % of the radcalnet_oc mixtures) uniform from 0 to
            H = 0.5, 1, 2, 4 km; OPAC continental_clean and maritime_clean with their default profiles (mixing
            layer and free troposphere); mineral_transported in an elevated layer at 3-5 km; WASO H = 2 km at AOT
            0.3. AOT(550) 0.1, VZA 0 and 40 deg, SZA 20, 40, 60 deg, 443-1610 nm.
``mask``    Land mask (Natural Earth 10 m) around VEIT, GABU and CORO on a 0.5 km grid, +/- 100 km (needs cartopy:
            run it with the radcalnet_oc environment).
``sites``   SMART-G with the land of the mask as an albedo map (env=5, albedo 1, sea black): dR_land at the
            platform for a nadir view and OLCI-like views from the east (VZA 35 deg) and the west (VZA 20 deg).
``analyse`` E(R) against the 6S functions, fit of 1 - F(R) as a sum of exponentials, and the land term at 865 nm
            for a land reflectance rho (dR_land(rho) ~ rho dR_land(1) (1 - S) / (1 - S rho), S from the runs).

Land albedo 1 and a black sea isolate the environment term; the sea surface reflection of the land light (second
order) is left out. The sun azimuth is the local-estimate azimuth (0, 90, 180, 270 deg from +x): the disk cases do
not depend on it, the sites a little (reported as a range).

Usage (SMART-G environment, GPU)::

    E=~/anaconda3/envs/smartg
    PATH=$E/bin:$PATH CUDA_HOME=$E SMARTG_DIR_AUXDATA=~/.cache/smartg_auxdata $E/bin/python smartg_environment.py radial
    ~/anaconda3/envs/py12/bin/python smartg_environment.py mask
    PATH=... $E/bin/python smartg_environment.py sites
    ~/anaconda3/envs/py12/bin/python smartg_environment.py analyse

Output: /data/radcalnet/studies/adjacency (smartg_radial.nc, land_mask.npz, smartg_sites.nc, analysis csv and png).
"""
import os
import sys
import time
import warnings

import numpy as np

ODIR = os.environ.get('ADJACENCY_DIR', '/data/radcalnet/studies/adjacency')
SITES = {'VEIT': (45.3139, 12.5083), 'GABU': (43.044624, 28.19319), 'CORO': (44.5458, 29.4466)}
WLS = [443., 665., 865., 1610.]
RADII = [1e-3, 0.1, 0.25, 0.5, 1., 2., 3., 5., 7.5, 10., 13., 15., 20., 25., 30., 40., 50., 75., 100., 1e5]
SZAS = [20., 40., 60.]
SAAS = [0., 90., 180., 270.]
VZAS = [0., 40.]
H_TOA = 120.                   # km, sensor altitude
N_PHOTONS = 1e7                # per run: about +/- 4e-5 on I(865) (land albedo 1)
GRID_KM, HALF_KM = 0.5, 100.   # land mask
#: viewing geometries of the sites: name -> (VZA, direction of travel of the line of sight, deg from +x = east)
SITE_VIEWS = {'nadir': (0., 0.), 'east_vza35': (35., 180.), 'west_vza20': (20., 0.)}


def atmospheres():
    """name -> (OPAC file, AOT(550), keyword arguments of AerOPAC); None for the Rayleigh atmosphere"""
    uniform = dict(h_mix_min=0., z_mix=99.)
    return {
        'rayleigh': None,
        'waso_H0.5': ('waso', 0.1, dict(uniform, h_mix_max=0.5)),
        'waso_H1': ('waso', 0.1, dict(uniform, h_mix_max=1.)),
        'waso_H2': ('waso', 0.1, dict(uniform, h_mix_max=2.)),
        'waso_H4': ('waso', 0.1, dict(uniform, h_mix_max=4.)),
        'waso_H2_aot0.3': ('waso', 0.3, dict(uniform, h_mix_max=2.)),
        'continental_clean': ('continental_clean', 0.1, {}),
        'maritime_clean': ('maritime_clean', 0.1, {}),
        'dust_3-5km': ('mineral_transported', 0.1, dict(h_mix_min=3., h_mix_max=5., z_mix=99.)),
    }


#: vertical grid (km, TOA to BOA): 0.1 km layers below 6 km, so that the aerosol layers of 0.5-5 km are resolved
GRID = np.concatenate([[120., 100., 80., 60., 50., 40., 35., 30., 25., 20., 17., 15., 13., 12., 11., 10., 9., 8., 7.],
                       np.round(np.arange(6., -0.05, -0.1), 1)])


def make_atm(case):
    from smartg.atmosphere import Atm1D, AerOPAC
    spec = atmospheres()[case]
    if spec is None:
        return Atm1D('afglms', grid=GRID)
    name, aot, kw = spec
    return Atm1D('afglms', comp=[AerOPAC(name, aot, 550., **kw)], grid=GRID)


def sensor(vza, travel_deg, x=0., y=0.):
    """sensor at H_TOA looking at (x, y) with zenith vza, the line of sight travelling towards travel_deg"""
    from smartg.smartg import Sensor
    d = H_TOA * np.tan(np.radians(vza))
    a = np.radians(travel_deg)
    return Sensor(pos_x=x - d * np.cos(a), pos_y=y - d * np.sin(a), pos_z=H_TOA, th_deg=180. - vza,
                  ph_deg=travel_deg, loc='ATMOS')


def smartg_run(S, atm, env, sen, n=N_PHOTONS):
    from smartg.smartg import LocalEstimate
    from smartg.surface import LambSurface
    from smartg.albedo import AlbedoCst
    le = LocalEstimate(th_deg=SZAS, phi_deg=SAAS)
    m = S.run(wavelength=WLS, atmosphere=atm, surface=LambSurface(alb=AlbedoCst(0.)), environment=env,
              n_photons=n, le=le, sensor=sen, progress=False)
    I = m['I_up (TOA)']
    return np.asarray(I.data, float).reshape(len(WLS), len(SAAS), len(SZAS))   # wl, saa, sza


def run_radial():
    import xarray as xr
    from smartg.smartg import Smartg
    from smartg.surface import Environment
    from smartg.albedo import AlbedoCst
    warnings.simplefilter('ignore')
    S = Smartg(back=True, double=True)
    cases = list(atmospheres())
    out = np.full((len(cases), len(VZAS), len(RADII), len(WLS), len(SZAS)), np.nan)
    t0 = time.time()
    for i, case in enumerate(cases):
        atm = make_atm(case)
        for j, vza in enumerate(VZAS):
            sen = sensor(vza, 0.)
            for k, R in enumerate(RADII):
                env = Environment(env=1, env_size=R, alb=AlbedoCst(1.))
                out[i, j, k] = smartg_run(S, atm, env, sen).mean(1)    # disk: azimuth-free, average the 4 azimuths
            print(f'{case} vza {vza:.0f}: dR(865) R0 {out[i, j, 0, 2, 1] - out[i, j, -1, 2, 1]:.5f}, '
                  f'{time.time() - t0:.0f} s', flush=True)
    ds = xr.Dataset({'I': (('case', 'vza', 'R', 'wl', 'sza'), out)},
                    coords={'case': cases, 'vza': VZAS, 'R': RADII, 'wl': WLS, 'sza': SZAS})
    ds.I.attrs = dict(long_name='TOA reflectance, black sea disk of radius R, Lambertian land albedo 1 outside')
    ds.attrs = dict(code='SMART-G backward, plane-parallel, afglms', n_photons=N_PHOTONS, h_toa_km=H_TOA,
                    aerosols=str({k: v for k, v in atmospheres().items()}))
    os.makedirs(ODIR, exist_ok=True)
    ds.to_netcdf(os.path.join(ODIR, 'smartg_radial.nc'))


def run_mask():
    import shapely
    import cartopy.io.shapereader as shpreader
    from pyproj import Transformer
    from shapely.ops import transform
    land = shapely.unary_union(list(shpreader.Reader(shpreader.natural_earth('10m', 'physical', 'land')).geometries()))
    edges = np.arange(-HALF_KM, HALF_KM + GRID_KM / 2, GRID_KM)
    centres = 0.5 * (edges[1:] + edges[:-1])
    X, Y = np.meshgrid(centres, centres, indexing='ij')      # x east, y north (km)
    out = {'edges': edges}
    for code, (lat, lon) in SITES.items():
        to_km = Transformer.from_crs(4326, f'+proj=aeqd +lat_0={lat} +lon_0={lon} +units=km', always_xy=True)
        local = transform(lambda x, y: to_km.transform(x, y),
                          land.intersection(shapely.box(lon - 1.6, lat - 1.2, lon + 1.6, lat + 1.2)))
        out[code] = shapely.contains_xy(local, X, Y)
        print(code, f'land fraction within 100 km: {out[code].mean():.3f}, '
                    f'coast at {local.distance(shapely.Point(0, 0)):.1f} km')
    os.makedirs(ODIR, exist_ok=True)
    np.savez_compressed(os.path.join(ODIR, 'land_mask.npz'), **out)


def run_sites():
    import xarray as xr
    from smartg.smartg import Smartg
    from smartg.surface import Environment
    from smartg.albedo import AlbedoCst, AlbedoMap
    warnings.simplefilter('ignore')
    mask = np.load(os.path.join(ODIR, 'land_mask.npz'))
    upper = np.append(mask['edges'], 1e6)
    S = Smartg(back=True, double=True)
    cases = ['rayleigh', 'waso_H1', 'waso_H2', 'continental_clean', 'dust_3-5km']
    views = list(SITE_VIEWS)
    out = np.full((len(SITES), len(cases), len(views), len(WLS), len(SAAS), len(SZAS)), np.nan)
    ref = np.full((len(cases), len(views), len(WLS), len(SAAS), len(SZAS)), np.nan)
    t0 = time.time()
    for i, case in enumerate(cases):
        atm = make_atm(case)
        for j, v in enumerate(views):
            sen = sensor(*SITE_VIEWS[v])
            ref[i, j] = smartg_run(S, atm, Environment(env=1, env_size=1e5, alb=AlbedoCst(1.)), sen)
            for s, code in enumerate(SITES):
                land = mask[code]
                # upper limits: (-inf, -100], the 400 cells of the mask, (100, +inf): the outer cells are sea
                ai = np.full((land.shape[0] + 2, land.shape[1] + 2), -1, dtype=np.int32)
                ai[1:-1, 1:-1][land] = 0
                amap = AlbedoMap(ai, upper, upper.copy(), [AlbedoCst(1.), AlbedoCst(0.)])
                out[s, i, j] = smartg_run(S, atm, Environment(env=5, x0=0., y0=0., alb=amap), sen)
                print(f'{code} {case} {v}: dR(865, sza 40) {np.mean(out[s, i, j, 2, :, 1] - ref[i, j, 2, :, 1]):.5f}, '
                      f'{time.time() - t0:.0f} s', flush=True)
    ds = xr.Dataset({'I': (('site', 'case', 'view', 'wl', 'saa', 'sza'), out),
                     'I_sea': (('case', 'view', 'wl', 'saa', 'sza'), ref)},
                    coords={'site': list(SITES), 'case': cases, 'view': views, 'wl': WLS, 'saa': SAAS, 'sza': SZAS})
    ds.attrs = dict(code='SMART-G backward, env=5 albedo map of Natural Earth 10 m land (albedo 1), black sea',
                    grid_km=GRID_KM, half_km=HALF_KM, views=str(SITE_VIEWS), n_photons=N_PHOTONS)
    ds.to_netcdf(os.path.join(ODIR, 'smartg_sites.nc'))


def f6s(r, kind):
    """6S cumulative environment function F(r) (r in km): share of the environment within r"""
    if kind == 'R':
        return 1 - (0.930 * np.exp(-0.08 * r) + 0.070 * np.exp(-1.10 * r))
    return 1 - (0.448 * np.exp(-0.27 * r) + 0.552 * np.exp(-2.83 * r))


def analyse():
    import pandas as pd
    import xarray as xr
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit
    rad = xr.open_dataset(os.path.join(ODIR, 'smartg_radial.nc'))
    dR = rad.I - rad.I.isel(R=-1)                         # environment signal from beyond R (land albedo 1)
    E = dR / dR.isel(R=0)                                 # cumulative fraction from beyond R
    R = rad.R.values[:-1]
    rows = []
    for case in rad.case.values:
        for vza in rad.vza.values:
            for wl in rad.wl.values:
                e = E.sel(case=case, vza=vza, wl=wl, sza=40.).values[:-1]
                # 6S: Rayleigh and aerosol parts weighted by their total environment signal (Rayleigh run)
                d_tot = float(dR.sel(case=case, vza=vza, wl=wl, sza=40.).isel(R=0))
                d_ray = float(dR.sel(case='rayleigh', vza=vza, wl=wl, sza=40.).isel(R=0))
                d_aer = max(d_tot - d_ray, 0.)
                e6 = (d_ray * (1 - f6s(R, 'R')) + d_aer * (1 - f6s(R, 'P'))) / d_tot
                for r_km in (5., 10., 13., 20., 25., 30., 50.):
                    k = int(np.argmin(np.abs(R - r_km)))
                    rows.append(dict(case=case, vza=vza, wl=wl, R_km=r_km, E_smartg=e[k], E_6s=e6[k],
                                     dR_R0=d_tot, aerosol_share=d_aer / d_tot))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ODIR, 'smartg_radial_summary.csv'), index=False)
    piv = t[(t.wl == 865.) & (t.R_km.isin([10., 13., 25., 30.]))].pivot_table(
        index=['case', 'vza'], columns='R_km', values=['E_smartg', 'E_6s'])
    print('Share of the environment signal from beyond R, 865 nm, SZA 40 (SMART-G | 6S)')
    print((100 * piv).round(1).to_string())
    print('\nEnvironment signal for uniform land of albedo 1 (dR at R0), SZA 40, and aerosol share')
    print(t[(t.R_km == 10.)].pivot_table(index=['case', 'vza'], columns='wl', values='dR_R0').round(4).to_string())

    # fit 1 - F(R) = a1 exp(-R/L1) + a2 exp(-R/L2) + (1 - a1 - a2) exp(-R/L3), 865 nm, SZA 40
    def model(r, a1, l1, a2, l2, l3):
        return a1 * np.exp(-r / l1) + a2 * np.exp(-r / l2) + (1 - a1 - a2) * np.exp(-r / l3)
    fits = []
    for case in rad.case.values:
        for vza in rad.vza.values:
            e = E.sel(case=case, vza=vza, wl=865., sza=40.).values[:-1]
            try:
                p, _ = curve_fit(model, R, e, p0=[0.4, 0.3, 0.4, 3., 20.], bounds=([0, 1e-3, 0, 0.1, 2], [1, 5, 1, 30, 300]),
                                 maxfev=20000)
            except RuntimeError:
                p = [np.nan] * 5
            fits.append(dict(case=case, vza=vza, a1=p[0], L1_km=p[1], a2=p[2], L2_km=p[3], a3=1 - p[0] - p[2], L3_km=p[4],
                             rms=float(np.sqrt(np.mean((model(R, *p) - e) ** 2)))))
    f = pd.DataFrame(fits)
    f.to_csv(os.path.join(ODIR, 'smartg_radial_fit_865.csv'), index=False)
    print('\nFit of 1 - F(R) at 865 nm, SZA 40 (three exponentials)')
    print(f.round(3).to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, vza in zip(axs, rad.vza.values):
        for i, case in enumerate(rad.case.values):
            ax.plot(R, E.sel(case=case, vza=vza, wl=865., sza=40.).values[:-1], color=f'C{i}', label=case)
        ray = rad.case.values.tolist().index('rayleigh')
        ax.plot(R, 1 - f6s(R, 'R'), 'k--', label='6S Rayleigh')
        ax.plot(R, 1 - f6s(R, 'P'), 'k:', label='6S aerosol')
        for d in (12.8, 22.9, 29.4):
            ax.axvline(d, color='0.7', lw=0.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-3, 1.05); ax.set_xlim(0.1, 100)
        ax.set_xlabel('radius of the sea disk R (km)'); ax.set_title(f'865 nm, SZA 40, VZA {vza:.0f}')
    axs[0].set_ylabel('share of the environment signal from beyond R')
    axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ODIR, 'smartg_radial_865.png'), dpi=130)

    path = os.path.join(ODIR, 'smartg_sites.nc')
    if os.path.exists(path):
        st = xr.open_dataset(path)
        d = (st.I - st.I_sea)                              # land albedo 1
        # spherical albedo from the uniform-land runs: dR(rho) = rho dR(1) (1 - S) / (1 - S rho)
        tot = dR.isel(R=0).sel(vza=0., sza=40.)
        print('\nLand term at the platforms, 865 nm, SZA 40 (1e-3), land reflectance 0.30 | 0.40; '
              'range over the sun azimuths')
        for code in st.site.values:
            for case in st.case.values:
                x = d.sel(site=code, case=case, wl=865., sza=40.)
                line = []
                for v in st.view.values:
                    y = x.sel(view=v).values
                    line.append(f'{v} {1e3 * 0.30 * y.mean():.2f} | {1e3 * 0.40 * y.mean():.2f} '
                                f'[{1e3 * 0.30 * y.min():.2f}-{1e3 * 0.30 * y.max():.2f}]')
                print(f'{code} {case:18s} ' + '; '.join(line))
        rows = []
        for code in st.site.values:
            for case in st.case.values:
                for v in st.view.values:
                    for wl in st.wl.values:
                        y = d.sel(site=code, case=case, view=v, wl=wl, sza=40.).values
                        rows.append(dict(site=code, case=case, view=v, wl=wl, dR_land_albedo1=y.mean(),
                                         dR_min=y.min(), dR_max=y.max()))
        pd.DataFrame(rows).to_csv(os.path.join(ODIR, 'smartg_sites_summary.csv'), index=False)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    {'radial': run_radial, 'mask': run_mask, 'sites': run_sites, 'analyse': analyse}.get(
        what, lambda: sys.exit(__doc__))()
