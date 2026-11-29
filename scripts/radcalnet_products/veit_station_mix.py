'''
Drift of the Sentinel-3 OLCI / RadCalNet-OC ratio at VEIT and the AERONET-OC station mix (ROADMAP task 31).

The VEIT simulations of the Cal/Val monitoring notebook merge the two SeaPRISMs of the Acqua Alta tower: ``Venise``
(alone until 2017-10, legacy instruments) and ``AAOT`` (from 2017-10, instruments 1001 and 1011; alone from 2023-03).
For each OLCI matchup (scenes without high or near-specular glint), the instrument of each station within +/- 60 min
gives the mix (Venise only, both, AAOT only). The script then reports:

- ``drift``: drift of the ratio at 443, 865 and 1020 nm (OLS with month and VZA, SZA terms; Theil-Sen from 2019),
  for all the matchups and for the AAOT-only ones;
- ``mix``: residual ratio (month and geometry removed) per station mix and per instrument;
- ``pairs``: concurrent Venise and AAOT measurements (within 10 min): AOT and Rrs per band, per year.

Results of 27 November 2026: the 1020 nm residual is -5.5 % with Venise only, -2.4 % with both, -0.3 % with AAOT
only (S3A; S3B -8.1, -4.2, -2.3 %). The stations agree within 1-2.5 % in AOT and 1-2 % in Rrs at 440-667 nm, but the
Venise Rrs is higher at 870 nm (9.0e-5 against 4.9e-5 sr-1) and 1020 nm (2.4e-5 against 0.1e-5 sr-1, up to 7e-4 in
2023). The reconstruction fits these bands, so the shift from Venise to AAOT makes the apparent drift. With the
AAOT-only matchups no band drifts significantly (443 nm +0.05 +/- 0.10 %/yr for S3A, 1020 nm +0.80 +/- 0.73).

Rerun of 28 November 2026 on the monitoring with AAOT only for VEIT (the simulation no longer uses Venise; the mix
column then only tells which stations existed): the 1020 nm residual is still -2.5 % (S3A) for the period with both
stations against -0.8 % with AAOT only, so that step is a period effect (S3A 2018), not the Venise input. Drift, all
matchups: 1020 nm S3A +1.52 +/- 0.57, S3B +0.22 +/- 0.71 %/yr; 443 nm +0.17 +/- 0.07 and +0.20 +/- 0.09 %/yr.

Writes ``<AEROSOL_PHASE_DIR>/veit_s3_station_mix.csv`` (one row per matchup).

Usage:
    python veit_station_mix.py [drift|mix|pairs|all]
'''
import os
import sys
import warnings

import aeronet_oc_db
import numpy as np
import pandas as pd
import scipy.stats as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'aerosol_phase'))
from phase_common import STUDY_DIR, load_s3  # noqa: E402

warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
STATIONS = ['Venise', 'AAOT']
OUT = os.path.join(STUDY_DIR, 'veit_s3_station_mix.csv')


def records(site):
    '''Times and instrument numbers of a station, levels 2.0 and 1.5 (level 2.0 kept for duplicates).'''
    frames = []
    for lev in ['lev20', 'lev15']:
        ds = aeronet_oc_db.open_site(site, level=lev)
        frames.append(pd.DataFrame({'t': ds.time.values, 'inst': ds.instrument.values}))
    return pd.concat(frames).drop_duplicates('t').sort_values('t').set_index('t')


def matchups():
    d, _ = load_s3('VEIT')
    t = pd.DatetimeIndex(d.time.values)
    df = pd.DataFrame({'t': t, 'plat': d.platform.values, 'month': t.month, 'yr': t.year + (t.dayofyear - 1) / 365.25,
                       'vza': d.vza.values, 'sza': d.sza.values})
    for b, name in [('Oa03', 'r443'), ('Oa17', 'r865'), ('Oa21', 'r1020')]:
        df[name] = 100 * (d.ratio_refl.sel(band=b).values - 1)
    for site in STATIONS:
        s = records(site)
        inst = []
        for ti in t:
            w = s.loc[ti - pd.Timedelta(minutes=60): ti + pd.Timedelta(minutes=60)]
            inst.append(int(w.inst.iloc[np.argmin(np.abs(w.index - ti))]) if len(w) else 0)
        df[site.lower()] = inst
    df['mix'] = np.select([(df.venise > 0) & (df.aaot > 0), df.venise > 0, df.aaot > 0],
                          ['both', 'Venise only', 'AAOT only'], 'none')
    return df


def design(g, time=True):
    cols = [np.ones(len(g))] + ([g.yr - g.yr.mean()] if time else [])
    cols += [g.vza - g.vza.mean(), g.sza - g.sza.mean()] + [(g.month == m).astype(float) for m in range(2, 13)]
    return np.column_stack(cols)


def ols_drift(g, y):
    X, yy = design(g), g[y].values
    ok = np.isfinite(yy)
    b, *_ = np.linalg.lstsq(X[ok], yy[ok], rcond=None)
    r = yy[ok] - X[ok] @ b
    se = np.sqrt(r @ r / (ok.sum() - X.shape[1]) * np.linalg.pinv(X[ok].T @ X[ok])[1, 1])
    return f'{b[1]:+.2f} +/- {se:.2f}'


def drift(df):
    print('drift of the ratio (%/yr): OLS with month and geometry terms | Theil-Sen from 2019 (90 % interval)')
    for p in ['S3A', 'S3B']:
        for sel, g in [('all', df[df.plat == p]), ('AAOT only', df[(df.plat == p) & (df.mix == 'AAOT only')])]:
            out = []
            for y in ['r443', 'r865', 'r1020']:
                h = g[g.yr >= 2019]
                ts = st.theilslopes(h[y], h.yr, 0.9)
                out.append(f'{y} {ols_drift(g, y)} | {ts[0]:+.2f} [{ts[2]:+.2f}, {ts[3]:+.2f}]')
            print(f'  {p} {sel:10s} N {len(g):3d}: ' + '   '.join(out))


def residuals(df):
    for y in ['r443', 'r865', 'r1020']:
        df[y + '_res'] = np.nan
        for _, g in df.groupby('plat'):
            X = design(g, time=False)
            ok = np.isfinite(g[y].values)
            b, *_ = np.linalg.lstsq(X[ok], g[y].values[ok], rcond=None)
            df.loc[g.index, y + '_res'] = g[y].values - X @ b
    return df


def mix(df):
    cols = ['r443_res', 'r865_res', 'r1020_res']
    g = df.groupby(['plat', 'mix'])
    print('residual ratio (%, month and geometry removed), median, by station mix:')
    print(g[cols].median().round(2).assign(N=g.size(), start=g.t.min().dt.strftime('%Y-%m'),
                                           end=g.t.max().dt.strftime('%Y-%m')).to_string())
    a = df[df.aaot > 0].groupby(['plat', 'aaot'])
    print('\nby AAOT instrument:'); print(a[cols].median().round(2).assign(N=a.size()).to_string())
    v = df[df.mix == 'Venise only'].groupby(['plat', 'venise'])
    print('\nby Venise instrument (Venise only):'); print(v[cols].median().round(2).assign(N=v.size()).to_string())


def pairs():
    def frame(site, tag):
        ds = aeronet_oc_db.open_site(site, level='lev20')
        f = pd.DataFrame({'t': ds.time.values})
        for w, wv in [(440, [440, 443]), (551, [551, 555, 560]), (667, [665, 667]), (870, [865, 870]), (1020, [1020])]:
            sel = [x for x in wv if x in ds.wl.values]
            for var in ['aot', 'Rrs_Lwn']:
                f[f'{var}{w}_{tag}'] = ds[var].sel(wl=sel).mean('wl', skipna=True).values
        return f.sort_values('t')
    m = pd.merge_asof(frame('Venise', 'V'), frame('AAOT', 'A'), on='t', direction='nearest',
                      tolerance=pd.Timedelta(minutes=10)).dropna(subset=['aot440_A'])
    print(f'concurrent Venise / AAOT level 2.0 within 10 min: {len(m)} pairs, {m.t.min():%Y-%m} - {m.t.max():%Y-%m}')
    rows = {}
    for c in ['aot440', 'aot551', 'aot870', 'aot1020', 'Rrs_Lwn440', 'Rrs_Lwn551', 'Rrs_Lwn667', 'Rrs_Lwn870', 'Rrs_Lwn1020']:
        x, y = m[c + '_V'], m[c + '_A']
        ok = np.isfinite(x) & np.isfinite(y)
        rows[c] = {'N': ok.sum(), 'Venise': np.median(x[ok]), 'AAOT': np.median(y[ok]), 'V - A': np.median((x - y)[ok])}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f'{v:.4g}'))
    m['year'] = m.t.dt.year
    t = m.groupby('year').apply(lambda g: pd.Series({
        'N': len(g), 'Rrs870 V-A': np.nanmedian(g.Rrs_Lwn870_V - g.Rrs_Lwn870_A),
        'Rrs1020 V': np.nanmedian(g.Rrs_Lwn1020_V), 'Rrs1020 A': np.nanmedian(g.Rrs_Lwn1020_A),
        'aot1020 V-A': np.nanmedian(g.aot1020_V - g.aot1020_A)}))
    print('\nper year (Rrs in sr-1):'); print(t.to_string(float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('drift', 'mix', 'all'):
        df = residuals(matchups())
        os.makedirs(STUDY_DIR, exist_ok=True)
        df.to_csv(OUT, index=False)
        if what in ('drift', 'all'):
            print('\n######## drift'); drift(df)
        if what in ('mix', 'all'):
            print('\n######## mix'); mix(df)
        print('\nwritten', OUT)
    if what in ('pairs', 'all'):
        print('\n######## pairs'); pairs()
