"""
Saturated cores of the H2O 1380 and 1880 nm windows: two-distribution photon path-length model of the path
reflectance (form 'ppld2' of radcalnet_oc.kernel.GasCoupling, ROADMAP task 14 / roadmap task A1).

Why. The fits of fullrange.py / fullrange_v5.py describe each CKD interval by an exponential sum recovered from
its direct transmittance Tg_dir(m), and select the samples by Tg_dir(m) < STRONG. In the saturated cores
Tg_dir is written as 0 by SOS-ABS (62 % of the v5 samples at 2 g cm-2: optical depths up to ~120 per air mass at
1375 nm), so these samples never enter the fit and the path transmittance T_atm of the model decays far too
fast there: MSI B10 0.12e-3 against 1.00e-3 for SOS-ABS (2 g cm-2, AOT 0.05).

What. (1) Exact CKD terms: vertical optical depth tau_i of each H2O term of each interval from the SOS-ABS
CKD tables (sosabs.ckd, 5 cm-1) and the mid-latitude summer profile of the sets (parsed from -AP.Log, column
rescaled to U); checked against the per-term optical thickness of -AP.Log (0.3 %) and against Tg_dir where it is
> 1e-3 (median ratio 1.007). The other gases (CO2, CH4 near 1435, 1600, 1650, 1960 nm) as one exponential per
interval, from the SOS-ABS Tg_dir at the lowest water vapour. (2) Model of T_atm per window, on wings (v3) and
cores (v5):

    T = sum_i a_i [(1 - f) G(eta x_i, s2) + f G(eta_h x_i, s2_h)],  x_i = tau_i m,  G(y, s2) = (1 + s2 y)^(-1/s2)

eta, s2 and logit(f) linear in (m - 2, aot - 0.1, ln(U/2)), eta_h and s2_h linear in aot - 0.1. The second,
heavy-tailed distribution is the light scattered above most of the water vapour (for a Rayleigh source above an
exponential absorber, T ~ x^(-H_w/H_R) at large x).

Result (28-29 November 2026, MSI B10 of dark water, median over the geometries, 1e-3): SOS-ABS 1.43 / 1.00 /
0.87 at 0.5 / 2 / 4 g cm-2 (AOT 0.05), ppld2 1.38 / 0.99 / 0.84; AOT 0.15 2.33 / 1.47 / 1.16 against 2.19 / 1.41 /
1.16; AOT 0.4 4.10 / 2.14 / 1.59 against 3.83 / 2.02 / 1.53 (single distribution refitted on the same samples:
0.71 at 2 g cm-2, AOT 0.05; table v5: 0.12). Channel rms of T_atm 0.037 / 0.043 in the wings (table v5: 0.045).

End to end (check_fullrange_s2.py --table gas_coupling_ppld_full_v6.csv, 29 November 2026): B10 0.38e-3 for the
28 scenes without cirrus against 0.50e-3 L1C (v5 0.26, v3 0.20), 0.42 against 0.70e-3 for all 57; correlation 0.60
(v5 0.74); other bands unchanged (2190 nm +0.02e-3).

Writes gas_coupling_ppld_full_v6.csv: table v5 with the 'atm' rows of H2O-1380 and H2O-1880 in form ppld2
(radcalnet_oc >= the form 'ppld2' of kernel.GasCoupling); check end to end with
``python check_fullrange_s2.py --table gas_coupling_ppld_full_v6.csv``.

Usage: python core_term.py [--n 80000]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coupling as cp  # noqa: E402
import fullrange as fr  # noqa: E402
import fullrange_v5 as f5  # noqa: E402

ROOT = os.environ.setdefault('SOS_ABS_ROOT', '/DATA/git/vrtc/RadiativeTransferCode-SOS')
DATA = os.environ.get('SOS_ABS_DATA', '/data/sos_abs_coupling')
OUT = os.path.join(DATA, 'core_term')
TABLE_V6 = os.path.join(HERE, 'gas_coupling_ppld_full_v6.csv')
M_W = 18.015 / 6.02214e23   # g per H2O molecule
# profile run: settings of the v3 / v5 sets (make_luts.py), one wavelength (the profile does not depend on it)
PROFILE_RUN = {'-ANG.Rad.NbGauss': 12, '-ANG.Aer.NbGauss': 20, '-SOS.Ipolar': 0, '-AP.Psurf': 1013., '-AP.HR': 8.0,
               '-AP.AerProfile.Type': 1, '-AP.AerHS.HA': 2.0, '-AER.Model': 1, '-AER.WMO.Model': 2,
               '-AER.Waref': 0.55, '-AER.AOTref': 0.05, '-SURF.Type': 1, '-SURF.Ind': 1.33, '-SURF.Glitter.Wind': 5.0,
               '-SURF.Alb': 0.0, '-AP.SpectralResol': 5.0, '-SOS.AbsModeCKD': 1, '-ANG.Thetas': 40.,
               '-SOS_Main.Wa': 1.375, '-AP.AbsProfile.Type': 2, '-AP.H2O': 2.0, '-AP.Log': 'ap.log'}


# ---------------------------------------------------------------------------
# CKD terms
# ---------------------------------------------------------------------------
def sosabs():
    try:
        import sosabs as s
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, 'python'))
        import sosabs as s
    return s


def profile():
    '''Gas profile of the sets (-AP.Log of one SOS-ABS run): z (km), p (hPa), t (K), h2o (vmr), nair (cm-3).'''
    log = os.path.join(OUT, 'profile', 'LOG', 'ap.log')
    if not os.path.exists(log):
        os.makedirs(os.path.join(OUT, 'profile'), exist_ok=True)
        sosabs().run(PROFILE_RUN, workdir=os.path.join(OUT, 'profile'), backend='exe')
    rows, on = [], False
    for line in open(log):
        if 'Gas profile' in line:
            on = True
            continue
        if on:
            p = line.split()
            if len(p) == 14 and p[0].isdigit():
                rows.append([float(x) for x in p[1:]])
            elif rows:
                break
    a = np.array(rows)
    # columns after LEVEL: ALT P T H2O CO2 O3 N2O CO CH4 O2 (ppmv), air density (cm-3), ...
    return dict(z=a[:, 0], p=a[:, 1], t=a[:, 2], h2o=a[:, 3] * 1e-6, nair=a[:, 10])


def h2o_terms(wl_nm, h2o):
    '''Weights a(wl, term) and vertical optical depths tau(h2o, wl, term) of the H2O CKD terms (5 cm-1).'''
    path = os.path.join(OUT, 'h2o_terms.nc')
    if os.path.exists(path):
        with xr.open_dataset(path) as ds:
            if ds.sizes['wl'] == len(wl_nm) and np.allclose(ds.wl.values, wl_nm):
                return ds.a.load(), ds.tau.load()
    pr = profile()
    col = np.trapezoid(pr['nair'] * pr['h2o'], pr['z'] * 1e5) * M_W     # g cm-2 of the profile of the log
    ds = sosabs().ckd.open_ckd(5)
    sub = ds.sel(wavenumber=1e7 / np.asarray(wl_nm), method='nearest')
    mid = lambda v: 0.5 * (v[1:] + v[:-1])
    lay = lambda v: xr.DataArray(v, dims='lay')
    p, t = lay(mid(pr['p'])), lay(mid(pr['t']))
    tau = []
    for u in h2o:
        s = u / col
        f = lay(mid(pr['h2o']) * s)
        k = sub.k_h2o.interp(h2o_fraction=f.clip(ds.h2o_fraction.min(), ds.h2o_fraction.max()),
                             h2o_pressure=p.clip(ds.h2o_pressure.min(), ds.h2o_pressure.max()),
                             h2o_temperature=t.clip(ds.h2o_temperature.min(), ds.h2o_temperature.max()))
        amount = lay(mid(pr['nair'] * pr['h2o']) * s * np.diff(pr['z'] * 1e5))
        tau.append((k * amount).sum('lay'))
    coords = {'wl': np.asarray(wl_nm), 'term': sub.term.values}
    a = xr.DataArray(sub.a.sel(gas='H2O').fillna(0.).values, coords=coords, dims=('wl', 'term'))
    tau = xr.DataArray(np.stack([x.values for x in tau]), coords={'h2o': np.asarray(h2o), **coords},
                       dims=('h2o', 'wl', 'term'))
    os.makedirs(OUT, exist_ok=True)
    xr.Dataset({'a': a, 'tau': tau}).to_netcdf(path)
    return a, tau


def check_terms(a, tau, tg):
    '''Ratio of the CKD-recomputed H2O transmittance to the SOS-ABS Tg_dir (Tg > 1e-3).'''
    r = ((a * np.exp(-tau * tg.m)).sum('term') / tg).where((tg > 1e-3) & (tg.m > 0))
    return float(r.median()), np.nanquantile(r.values, [0.05, 0.95])


def other_gases(a, tau, tg):
    '''Optical depth per air mass of the other gases, one exponential per interval, from the SOS-ABS Tg_dir at
    the lowest water vapour (independent of U).'''
    r = (tg / (a * np.exp(-tau * tg.m)).sum('term')).where((tg > 1e-3) & (tg.m >= 1)).isel(h2o=0)
    return (-np.log(r.clip(max=1.)) / tg.m).median('m').fillna(0.).clip(min=0.)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def G(y, s2):
    s2 = np.maximum(s2, 1e-4)
    return np.exp(-np.log1p(s2 * y) / s2)


def lin(c, m, aot, u):
    return c[0] + c[1] * (m - 2) + c[2] * (aot - 0.1) + c[3] * np.log(u / cp.H2O_REF)


def model_t(p, x, m, aot, u, mixture=True):
    '''Transmittance of one exponential term of optical path x (..., term); m, aot, u broadcast to x[..., 0].
    p: c (4), s (4) and, for the mixture, f (4), eta_h (2), s2_h (2).'''
    g = G(lin(p[0:4], m, aot, u)[..., None] * x, lin(p[4:8], m, aot, u)[..., None])
    if not mixture:
        return g
    f = (1 / (1 + np.exp(-lin(p[8:12], m, aot, u))))[..., None]
    eh = np.maximum(p[12] + p[13] * (aot - 0.1), 1e-4) * np.ones_like(m)
    sh = np.maximum(p[14] + p[15] * (aot - 0.1), 1e-3) * np.ones_like(m)
    return (1 - f) * g + f * G(eh[..., None] * x, sh[..., None])


def samples(both, a, tau, w, n, seed=0):
    lo, hi = fr.WINDOWS_FULL[w]
    obs = both['T'].Tatm.where(both['geo'].valid).sel(wl=slice(lo, hi - 1e-9))
    st = obs.stack(pt=obs.dims).dropna('pt')
    st = st.isel(pt=np.random.default_rng(seed).choice(st.sizes['pt'], min(n, st.sizes['pt']), replace=False))
    sel = {k: xr.DataArray(st[k].values, dims='pt') for k in obs.dims}
    m = both['geo'].m.sel({k: sel[k] for k in both['geo'].m.dims}).values
    return dict(T=st.values, a=a.sel(wl=sel['wl']).transpose('pt', 'term').values,
                x=tau.sel(wl=sel['wl'], h2o=sel['h2o']).transpose('pt', 'term').values * m[:, None],
                m=m, aot=sel['aot_ref'].values, u=sel['h2o'].values,
                core=both['set'].sel(wl=sel['wl']).values == 'v5')


def fit(both, a, tau, w, n, mixture=True):
    s = samples(both, a, tau, w, n)
    p0 = [0.5, 0, 0, 0, 0.3, 0, 0, 0] + ([-1.1, -0.1, -8., 0., 0.03, 0., 4., 0.] if mixture else [])
    res = least_squares(lambda p: (s['a'] * model_t(p, s['x'], s['m'], s['aot'], s['u'], mixture)).sum(1) - s['T'],
                        p0, x_scale='jac', method='trf')
    e = res.fun
    return res.x, {'window': w, 'model': 'ppld2' if mixture else 'ppld',
                   'rms_wing': float(np.sqrt(np.mean(e[~s['core']] ** 2))),
                   'rms_core': float(np.sqrt(np.mean(e[s['core']] ** 2))), 'bias_core': float(e[s['core']].mean())}


def apply(both, a, tau, params, mixture=True):
    '''Model T_atm on the grid of ``both`` (wl, h2o, sza, vza, aot_ref).'''
    T, m = both['T'], both['geo'].m
    parts = []
    for w, p in params.items():
        lo, hi = fr.WINDOWS_FULL[w]
        x = (tau.sel(wl=slice(lo, hi - 1e-9)) * m).transpose('wl', 'h2o', 'sza', 'vza', 'term')
        mm = m.broadcast_like(x.isel(term=0)).values
        u = x.h2o.values[None, :, None, None]
        aw = a.sel(wl=slice(lo, hi - 1e-9)).values[:, None, None, None, :]
        t = [(aw * model_t(p, x.values, mm, v, u, mixture)).sum(-1) for v in T.aot_ref.values]
        parts.append(xr.DataArray(np.stack(t, -1), dims=('wl', 'h2o', 'sza', 'vza', 'aot_ref'),
                                  coords={'wl': x.wl, 'h2o': x.h2o, 'sza': x.sza, 'vza': x.vza,
                                          'aot_ref': T.aot_ref.values}))
    return xr.concat(parts, 'wl').reindex(wl=T.wl).where(both['geo'].valid)


def table_rows(both, params):
    '''Rows of the 'atm' term in form ppld2 (columns of kernel.GasCoupling).'''
    geo = both['geo']
    m = geo.m.where(geo.valid)
    rows = []
    for w, p in params.items():
        lo, hi = fr.WINDOWS_FULL[w]
        rows.append({'window': w, 'wl_min': lo, 'wl_max': hi, 'term': 'atm', 'form': 'ppld2',
                     **{f'c{i}': p[i] for i in range(4)}, **{f's{i}': p[4 + i] for i in range(4)},
                     **{f'f{i}': p[8 + i] for i in range(4)}, 'eh0': p[12], 'eh1': p[13], 'sh0': p[14], 'sh1': p[15],
                     'm_min': float(m.min()), 'm_max': float(m.max()),
                     'aot_min': float(both['T'].aot_ref.min()), 'aot_max': float(both['T'].aot_ref.max()),
                     'h2o_min': float(both['T'].h2o.min()), 'h2o_max': float(both['T'].h2o.max())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=80000, help='samples of each fit')
    args = ap.parse_args()
    fr.use_full_windows()

    lut3, eff3 = f5.load_set(fr.DATA_V3)
    _, eff5 = f5.load_set(f5.DATA_V5, ref=lut3)
    t2 = cp.tg_of_m(eff3['tg'], 2.).sel(h2o=2.0)
    eff3 = f5.subset(f5.merge([eff3], ['v3']), (t2 <= 0.999).values)
    eff5 = f5.merge([eff5], ['v5'])
    keys = ('geo', 'T', 'eta', 'tg', 'dec')
    both = f5.merge([{k: eff3[k] for k in keys}, {k: eff5[k] for k in keys}], ['v3', 'v5'])
    wl, tg = both['T'].wl.values, both['tg']

    a, tau = h2o_terms(wl, tg.h2o.values)
    med, q = check_terms(a, tau, tg)
    print(f'H2O CKD terms recomputed / SOS-ABS Tg_dir (Tg > 1e-3): median {med:.4f}, 5-95 % {q.round(3)}')
    tau_o = other_gases(a, tau, tg)
    print(f'other gases: tau > 0.01 in {int((tau_o > 0.01).sum())} intervals (max {float(tau_o.max()):.2f})')
    tau = tau + tau_o
    print(f'recomputed with the other gases: median {check_terms(a, tau, tg)[0]:.4f}, '
          f'5-95 % {check_terms(a, tau, tg)[1].round(3)}')

    rows, params = [], {'ppld': {}, 'ppld2': {}}
    for mixture, name in ((False, 'ppld'), (True, 'ppld2')):
        for w in f5.WINDOWS:
            p, st = fit(both, a, tau, w, args.n, mixture)
            params[name][w] = p
            rows.append(st)
    print('\nchannel error of T_atm (model - SOS-ABS), sampled geometries, AOT and H2O:')
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    T = both['T']
    band = {'SOS-ABS': f5.band_path_reflectance(both, T.Tatm, *f5.B10)}
    for name, p in params.items():
        band[name] = f5.band_path_reflectance(both, apply(both, a, tau, p, name == 'ppld2'), *f5.B10)
    df = xr.Dataset({k: v.where(both['geo'].valid) for k, v in band.items()}).to_dataframe().reset_index()
    df = df.dropna(subset=['SOS-ABS'])
    print('\nMSI B10 path reflectance of dark water (1e-3), median over the geometries '
          '(ppld: single distribution refitted on the same samples):')
    print((df.groupby(['aot_ref', 'h2o'])[list(band)].median() * 1e3).round(3).to_string())

    v5 = pd.read_csv(f5.TABLE_V5, comment='#')
    new = table_rows(both, params['ppld2'])
    keep = ~((v5.term == 'atm') & v5.window.isin(new.window))
    out = pd.concat([v5[keep], new], ignore_index=True).sort_values(['wl_min', 'term'], kind='stable')
    with open(TABLE_V6, 'w') as f:
        f.write('# photon path-length coupling table, set v3 + v5; atm of H2O-1380 / H2O-1880 in form ppld2 '
                '(two path distributions, saturated cores; core_term.py)\n')
        out.to_csv(f, index=False, float_format='%.6g')
    print('\nwritten', TABLE_V6)


if __name__ == '__main__':
    main()
