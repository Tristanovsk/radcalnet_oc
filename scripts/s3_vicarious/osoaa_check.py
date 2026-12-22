'''
Path reflectance of radcalnet_oc at high and low sun (South Indian Ocean cases) against direct radiative transfer runs.

The ratio OLCI-A / simulation rises by about 1 % per 10 deg of sun zenith angle (sentinel3_sio_rayleigh_calibration.ipynb).
This script checks the simulated path reflectance at SZA 35 and 60 deg, for the typical atmosphere of the selected cases
(1020 hPa, wind 5 m/s, no aerosol or AOT(550) 0.05 of the mixture 0.65 MACL + 0.35 WASO):

``osoaa``    direct OSOAA runs of these conditions, none of which is a node of the look-up table (SZA 35, wind 5, 450-850 nm,
             AOT 0.05, the mixture as one aerosol), plane-parallel and with a spherical shell for the solar beam. The table
             was itself computed with OSOAA: this tests its use (interpolations, mixing, pressure) and the plane-parallel
             assumption, not OSOAA.
``smartg``   the same atmospheres with SMART-G (backward Monte Carlo, GPU), an independent code: tests OSOAA.
             Difference of set-up: SMART-G with the shadowing of the waves, OSOAA (and the table) without. For molecules only at
             850 nm and SZA 60 it lowers SMART-G by 1.2 to 1.9 %; without it (``shadow=False``) both agree within about 0.2 %.
``compare``  tables of the differences and their change between SZA 35 and 60.

    python osoaa_check.py osoaa [n processes]        # py12 environment
    PATH=$E/bin:$PATH CUDA_HOME=$E SMARTG_DIR_AUXDATA=~/.cache/smartg_auxdata $E/bin/python osoaa_check.py smartg [photons]
    python osoaa_check.py compare                    # E: SMART-G environment
'''
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

OUT = '/data/radcalnet/studies/s3_vicarious_sio/osoaa_check'
os.environ.setdefault('OSOAA_ROOT', '/DATA/VRTC/OSOAA_harmel')     # auxiliary files of OSOAA, read only
RUNNER = '/home/harmel/Dropbox/Dropbox/work/git/vrtc/radcalnet_oc/scripts/rayleigh_pressure'
SCATMAT = '/DATA/git/vrtc/mopsmap_tbx/scatmat/ascii/scat_mat_opac_{}_wl{:.1f}.csv'
MIX = {'MACL_rh70': 0.65, 'WASO_rh0': 0.35}
WLS, SZAS = [0.45, 0.55, 0.65, 0.85], [35, 60]
PRESSURE, WIND, AOT, P_LUT = 1020., 5., 0.05, 1015.2
VZAS, AZIS = [10., 23., 33., 40.], [90., 115., 140., 165.]
TYPICAL = {35: (33., 165.), 60: (23., 115.)}            # median geometry (vza, azi) of the cases


def read_scatmat(model, wl):
    lines = open(SCATMAT.format(model, wl * 1000)).read().splitlines()
    cext, csca = (float(line.split(':')[1]) for line in lines[:2])
    return cext, csca, np.array([x.split() for x in lines[4:] if x.strip()], float)


def mixture(wl):
    '''Extinction, scattering (relative to the extinction at 550 nm) and matrix (angle, s11, ratios to s11) of the mixture.'''
    ext = sca = 0
    total = 0
    for model, share in MIX.items():
        e550 = read_scatmat(model, 0.55)[0]
        e, s, m = read_scatmat(model, wl)
        w = share * s / e550
        ext, sca = ext + share * e / e550, sca + w
        total = total + w * np.column_stack([m[:, 1], m[:, 1:2] * m[:, 2:]])
        angle = m[:, 0]
    s11 = total[:, 0]
    return ext, sca, np.column_stack([angle, s11 / sca, total[:, 1:] / s11[:, None]])


def write_mixture(wl):
    file = f'{OUT}/scatmat/mix_wl{wl * 1000:.1f}.csv'
    ext, sca, m = mixture(wl)
    with open(file, 'w') as f:
        f.write(f'Cext : {ext:12.6e}\nCsca : {sca:12.6e}\nNb angles : {len(m)}\nangle s11 minus_s12 s22 s33\n')
        np.savetxt(f, m, fmt='%.8e')
    return file


def osoaa_case(case):
    import xarray as xr
    sys.path.insert(0, RUNNER)
    from run_pressure import EXE, EXE_DIR, FILES, KEYS, lut_file
    name, aot, wl, spherical, szas, wind, pressure = case
    ofile = f'{OUT}/osoaa/{name}.nc'
    if os.path.exists(ofile):
        return name, 0.
    # parameters of the table: a run of the 0.5 um node, and the wavelength-dependent ones of the runs at the wavelength
    at = xr.open_dataset(lut_file('0.1' if aot else '0.0000', 'MACL_rh70' if aot else 'COAV_rh70', '2', 0.5)).attrs
    args = {k: at[k] for k in KEYS}
    if wl != 0.5:
        at = xr.open_dataset(lut_file('0.1', 'MACL_rh70', '2', wl)).attrs
        args.update({k: at[k] for k in ('OSOAA.Wa', 'AP.MOT', 'DPOL.AIR', 'SEA.Ind')})
    args.update({'AP.MOT': f'{float(at["AP.MOT"]) * pressure / P_LUT:.14f}', 'SEA.Wind': f'{wind:g}'})
    if aot:
        args.update({'AER.AOTref': f'{aot:g}', 'AER.ExtData': f'{OUT}/scatmat/mix_wl{wl * 1000:.1f}.csv',
                     'AER.ExtDataWaRef': f'{OUT}/scatmat/mix_wl550.0.csv'})
    if spherical:
        args['ATM.Spherical'] = '1'
    root = f'{OUT}/work/{name}'
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    args.update({'OSOAA.ResRoot': root, 'AER.DirMie': f'{OUT}/db/MIE_AER', 'HYD.DirMie': f'{OUT}/db/MIE_HYD',
                 'SEA.Dir': f'{OUT}/db/SURF_MATR', **FILES})
    t0, adv = time.time(), f'{root}/Advanced_outputs'
    for i, sza in enumerate(szas):
        cmd = [EXE] + [x for k, v in {**args, 'ANG.Thetas': str(sza)}.items() for x in (f'--{k}', str(v))]
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f'{name} sza {sza}: {(r.stderr + r.stdout)[-600:]}')
        shutil.copy(f'{adv}/RESLUM_Advanced_UP.txt', f'{root}/up_{sza}.txt')
        with open(f'{adv}/stokes_profile.txt', 'a') as fs, open(f'{adv}/fluxes_profile.txt', 'a') as ff:
            up = open(f'{adv}/RESLUM_Advanced_UP.txt').read().splitlines(True)
            down = open(f'{adv}/flux_down.txt').read().splitlines(True)
            line = ' '.join(cmd) + '\n'
            fs.writelines([line, *up] if i == 0 else up[35:])
            ff.writelines([line, *down] if i == 0 else down[31:])
    r = subprocess.run([sys.executable, f'{EXE_DIR}/lut_package/lut_generator.py', root, ofile], cwd=EXE_DIR,
                       capture_output=True, text=True)
    # with aerosols the converter may stop on the aerosol metadata after writing the radiances (see run_pressure.py)
    if not os.path.exists(ofile):
        raise RuntimeError(f'{name} conversion: {r.stderr[-800:]}')
    shutil.rmtree(root)
    return name, time.time() - t0


def run_osoaa(jobs):
    for d in ('osoaa', 'work', 'scatmat', 'db/MIE_AER', 'db/MIE_HYD', 'db/SURF_MATR'):
        os.makedirs(f'{OUT}/{d}', exist_ok=True)
    for wl in WLS:
        write_mixture(wl)
    case = lambda aot, wl, sph: (f'aot{aot:g}_wl{wl:.3f}_{"pss" if sph else "pp"}', aot, wl, sph, SZAS, WIND, PRESSURE)
    # a node of the table, to check that the present executable reproduces it
    first = [('node_aot0_ws2_wl0.500', 0., 0.5, False, [60], 2., P_LUT)] + [case(0., wl, False) for wl in WLS]
    rest = [case(0., wl, True) for wl in WLS] + [case(AOT, wl, s) for wl in WLS for s in (False, True)]
    for cases in (first, rest):                         # the first runs compute the surface matrices
        with ProcessPoolExecutor(jobs) as ex:
            for name, dt in ex.map(osoaa_case, cases):
                print(name, f'{dt:.0f} s', flush=True)


def osoaa(name, vza=VZAS, azi=AZIS):
    '''TOA path reflectance I / mu0 (sza, vza, azi).'''
    import xarray as xr
    f = f'{OUT}/osoaa/{name}.nc'
    i = xr.open_dataset(f, group='stokes/up').I.isel(z=-1).assign_coords(sza=xr.open_dataset(f).sza.values.astype(float))
    return (i / np.cos(np.radians(i.sza))).interp(vza=vza, azi=azi)


def run_smartg(photons, batches=4, shadow=True):
    import xarray as xr
    from smartg.atmosphere import AerUser, Atm1D
    from smartg.sensor import Sensor
    from smartg.smartg import LocalEstimate, Smartg
    from smartg.surface import RoughSurface
    H = 100.
    grid = np.concatenate([np.arange(100., 20., -5.), np.arange(20., 6., -1.), np.arange(6., 0., -0.2), [0.]])
    layers = lambda h: (lambda c: np.diff(np.concatenate([[0.], c])) / c[-1])(np.exp(-grid / h) - np.exp(-grid[0] / h))
    out = np.full((2, len(WLS), batches, len(VZAS), len(AZIS), len(SZAS)), np.nan)
    code = Smartg(back=True, double=True)
    t0 = time.time()
    for k, wl in enumerate(WLS):
        with np.load(f'{OUT}/optics.npz') as o:
            tau, depol, n = o['tau'][k], o['depol'][k], o['n'][k]
        ext, sca, m = mixture(wl)
        theta = np.linspace(0., 180., 7201)
        s11 = np.exp(np.interp(theta, m[:, 0], np.log(m[:, 1])))
        s11 *= 2 / np.trapezoid(s11 * np.sin(np.radians(theta)), np.radians(theta))
        phase = np.zeros((1, 1, 4, theta.size))
        phase[0, 0, 0], phase[0, 0, 1] = s11, -s11 * np.interp(theta, m[:, 0], m[:, 2])
        phase[0, 0, 2] = s11 * np.interp(theta, m[:, 0], m[:, 4])
        aer = AerUser(aod=np.array([[AOT * ext]]), ssa=np.array([[sca / ext]]), phase=phase, hum=np.array([0.]),
                      wavelength=np.array([wl * 1000]), theta=theta, h_mix_min=0., h_mix_max=grid[0], z_mix=2.)
        for a, comp in enumerate(([], [aer])):
            atm = Atm1D('afglus', comp=comp, grid=grid, prof_ray=(tau * layers(8.))[None], prof_abs=np.zeros((1, grid.size)))
            for v, vza in enumerate(VZAS):
                d = H * np.tan(np.radians(vza))
                sensor = Sensor(pos_x=0., pos_y=d, pos_z=H, th_deg=180. - vza, ph_deg=270., loc='ATMOS')
                # convention of glint_adjacency_smartg.py: relative azimuth 180 deg (specular side in coxmunk) is the Sun at
                # 270 deg for a sensor at 90 deg; the convention of radcalnet_oc is 0 deg on the glint side
                le = LocalEstimate(th_deg=[float(s) for s in SZAS], phi_deg=[(270. + z) % 360 for z in AZIS])
                for b in range(batches):
                    r = code.run(wavelength=[wl * 1000], atmosphere=atm, sensor=sensor, le=le, n_photons=photons / batches,
                                 surface=RoughSurface(wind=WIND, brdf=True, nh2o=float(n), wave_shadow=shadow),
                                 depol=float(depol), seed=1 + b + 100 * v, polarization='vector', progress=False)
                    out[a, k, b, v] = np.asarray(r['I_up (TOA)'].values).reshape(len(AZIS), len(SZAS))
                print(wl, a, vza, np.round(out[a, k, :, v].mean(0), 5).tolist(), f'{time.time() - t0:.0f} s', flush=True)
            print(wl, 'aerosol' if a else 'rayleigh', f'{time.time() - t0:.0f} s', flush=True)
    dims = ('aot', 'wl', 'batch', 'vza', 'azi', 'sza')
    xr.Dataset({'R': (dims, out)}, coords=dict(aot=[0., AOT], wl=WLS, vza=VZAS, azi=AZIS, sza=SZAS),
               attrs=dict(code='SMART-G backward, plane-parallel, vector', photons=photons)).to_netcdf(f'{OUT}/smartg.nc')


def optics():
    '''Rayleigh optical thickness, depolarisation and water index of the OSOAA runs, for SMART-G.'''
    import xarray as xr
    at = [xr.open_dataset(f'{OUT}/osoaa/aot0_wl{wl:.3f}_pp.nc').attrs for wl in WLS]
    np.savez(f'{OUT}/optics.npz', tau=[float(a['AP.MOT']) for a in at], depol=[float(a['DPOL.AIR']) for a in at],
             n=[float(a['SEA.Ind']) for a in at])


def glint_angle(sza, vza, azi):
    '''Angle between the view and the specular direction (deg), relative azimuth 0 on the glint side.'''
    s, v = np.radians(sza), np.radians(vza)
    return np.degrees(np.arccos(np.clip(np.cos(s) * np.cos(v) + np.sin(s) * np.sin(v) * np.cos(np.radians(azi)), -1, 1)))


def package():
    '''Path reflectance of radcalnet_oc without gases (aot, wl, sza, vza, azi).'''
    import warnings

    import radcalnet_oc as radoc
    import xarray as xr
    warnings.simplefilter('ignore')
    models = ['ARCT_rh70', 'COAV_rh70', 'DESE_rh70', 'MACL_rh70', 'URBA_rh70', 'WASO_rh0']
    out = []
    for sza in SZAS:
        db = xr.Dataset(coords={'time': [0, 1], 'wl': np.arange(400., 751., 50.)})
        for k, v in dict(sza=sza, pressure=PRESSURE, tcwv=20., tco3=0.006, tcno2=2e-6, wind=WIND, aot865=np.nan,
                         ang_exp=np.nan, day_of_year=100).items():
            db[k] = 'time', np.full(2, float(v))
        db['aot550'] = 'time', [0., AOT]
        db['Rrs'] = ('time', 'wl'), np.zeros((2, db.sizes['wl']))
        p = radoc.Process(db, vza=xr.DataArray(VZAS, coords={'vza': VZAS}, dims='vza'),
                          azi=xr.DataArray(AZIS, coords={'azi': AZIS}, dims='azi'))
        p.execute(aerosol_combination=[MIX.get(m, 0.) for m in models])
        r = (p.Ratm / p.Tg_atm).interp(wl=np.array(WLS) * 1000)
        out.append(r.transpose('time', 'wl', 'vza', 'azi').values)
    return xr.DataArray(np.stack(out, 2), coords=dict(aot=[0., AOT], wl=WLS, sza=SZAS, vza=VZAS, azi=AZIS),
                        dims=('aot', 'wl', 'sza', 'vza', 'azi'))


def compare():
    import pandas as pd
    import xarray as xr
    sys.path.insert(0, RUNNER)
    from run_pressure import lut_file
    f = lut_file('0.0000', 'COAV_rh70', '2', 0.5)
    ref = xr.open_dataset(f, group='stokes/up').I.isel(z=-1).assign_coords(sza=xr.open_dataset(f).sza.values).sel(sza=60)
    new = xr.open_dataset(f'{OUT}/osoaa/node_aot0_ws2_wl0.500.nc', group='stokes/up').I.isel(z=-1).squeeze()
    print(f'node of the table against the present executable: largest difference {100 * float(abs(new / ref - 1).max()):.4f} %')
    runs = {m: xr.concat([xr.concat([osoaa(f'aot{a:g}_wl{w:.3f}_{m}') for w in WLS], 'wl') for a in (0., AOT)], 'aot')
            .assign_coords(wl=WLS, aot=[0., AOT]) for m in ('pp', 'pss')}
    pkg = package()
    diff = {'radcalnet_oc / OSOAA - 1': pkg / runs['pp'] - 1, 'spherical / plane-parallel - 1': runs['pss'] / runs['pp'] - 1}
    if os.path.exists(f'{OUT}/smartg.nc'):
        s = xr.open_dataset(f'{OUT}/smartg.nc').R
        # SMART-G has the direct sunglint, the path reflectance has not: views near the glint are left out
        s = s.where(glint_angle(s.sza, s.vza, s.azi) > 50)
        diff['OSOAA / SMART-G - 1'] = runs['pp'] / s.mean('batch') - 1
        noise = 100 * s.std('batch', ddof=1) / 2 / s.mean('batch')
        print(f'SMART-G noise (1 sigma, %): median {float(noise.median()):.3f}, max {float(noise.max()):.3f}')
    rows = []
    for name, d in diff.items():
        for a in (0., AOT):
            for wl in WLS:
                q = 100 * d.sel(aot=a, wl=wl)
                t = [float(q.sel(sza=z, vza=TYPICAL[z][0], azi=TYPICAL[z][1])) for z in SZAS]
                rows.append({'comparison (%)': name, 'aot': a, 'nm': int(wl * 1000), 'SZA 35': t[0], 'SZA 60': t[1],
                             'change 35 to 60': t[1] - t[0],
                             **{f'range {z}': f'{float(q.sel(sza=z).min()):+.2f} {float(q.sel(sza=z).max()):+.2f}' for z in SZAS}})
    # effect on the ratio OLCI / simulation once the AOT is retrieved again at 850 nm: (R_reference - R_package) that remains
    slope = (runs['pp'].sel(aot=AOT) - runs['pp'].sel(aot=0.)) / AOT
    reference = {'direct OSOAA': runs['pp'], 'spherical shell': runs['pss'] - runs['pp'] + pkg}
    if os.path.exists(f'{OUT}/smartg.nc'):
        reference['SMART-G'] = s.mean('batch')
    closed = []
    for name, ref in reference.items():
        d = (pkg - ref).sel(aot=AOT)
        effect = 100 * (d - slope * d.sel(wl=0.85) / slope.sel(wl=0.85)) / pkg.sel(aot=AOT)
        for wl in WLS[:-1]:
            v = [float(effect.sel(wl=wl, sza=z, vza=TYPICAL[z][0], azi=TYPICAL[z][1])) for z in SZAS]
            closed.append({'simulation replaced by': name, 'nm': int(wl * 1000), 'ratio change SZA 35 (%)': v[0],
                           'SZA 60 (%)': v[1], 'explained 35 to 60 (%)': v[1] - v[0]})
    closed = pd.DataFrame(closed).round(2)
    closed.to_csv(f'{OUT}/effect_on_ratio.csv', index=False)
    t = pd.DataFrame(rows).round(3)
    t.to_csv(f'{OUT}/comparison.csv', index=False)
    xr.Dataset({'osoaa': runs['pp'], 'osoaa_spherical': runs['pss'], 'package': pkg}).to_netcdf(f'{OUT}/path_reflectance.nc')
    print(t.to_string(index=False))
    print(closed.to_string(index=False))


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'osoaa':
        run_osoaa(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
        optics()
    elif what == 'smartg':
        run_smartg(float(sys.argv[2]) if len(sys.argv) > 2 else 1e8)
    else:
        compare()
