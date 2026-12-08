"""
Figures of the RadCalNet WG presentation of 7 December 2026 (model update, AERONET-OC application, Sentinel-2 and
Sentinel-3 results of the site documents, adjacency). Style of the author: Times / STIX, large fonts, Spectral_r and
the navy-to-red colormap.

    python make_figures.py [model] [results] [adjacency] [scatter] [report] [rgb]

model:     examples computed with radcalnet_oc (clear-water template, tutorial settings)
results:   three-site figures from the tables of the U documents (media/v1.3/*.csv)
adjacency: SMART-G / CAMS site term at 865 nm (/data/radcalnet/studies/adjacency)
scatter:   VEIT Sentinel-2 matchups per band (statement_figures.matchups)
rgb:       Sentinel-2 RGB of the sites with labels sized for slide 14 (site_rgb.plot_site)
report:    the other U-report figures of the deck (VEIT products, matchup flags, ROI maps of the 3 sites)
"""
import logging
import sys
from importlib.resources import files
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

rc = {"font.family": "serif", "mathtext.fontset": "stix"}
plt.rcParams.update(rc)
#: Times New Roman is not installed for matplotlib on strabon: Nimbus Roman (URW Times clone) before DejaVu Serif
SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral"]
plt.rcParams["font.serif"] = SERIF + plt.rcParams["font.serif"]
plt.rcParams.update({'font.size': 18, 'axes.labelsize': 20, 'legend.fontsize': 15, 'xtick.labelsize': 16,
                     'ytick.labelsize': 16, 'axes.titlesize': 19, 'savefig.dpi': 200})
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

CMAP = mpl.colors.LinearSegmentedColormap.from_list("", ['navy', "blue", 'lightskyblue', 'gray', 'yellowgreen',
                                                         'forestgreen', 'orange', 'red'])
SPEC = plt.cm.Spectral_r
OUT = Path('/home/harmel/Gdrive/radcalnet/presentation/wg_20261207/figures')
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parents[3]
LATEX = REPO / 'reports/ESA_official/latex'
SITES = {'VEIT': LATEX / 'QA4EO-WGCV-RadCalNet-Venise-U-v1/media/v1.3',
         'GABU': LATEX / 'QA4EO-WGCV-RadCalNet-Galata-U-v1/media/v1.3',
         'CORO': LATEX / 'QA4EO-WGCV-RadCalNet-CORO-U-v1/media/v1.3'}
SITE_COLORS = {'VEIT': 'navy', 'GABU': 'forestgreen', 'CORO': 'orange'}
SITE_NAMES = {'VEIT': 'VEIT (Venise / AAOT)', 'GABU': 'GABU (Galata)', 'CORO': 'CORO (Section-7)'}


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    plt.close(fig)
    print('written', OUT / f'{name}.png')


# ------------------------------------------------------------------------------------------------- model examples
def model_figures():
    import radcalnet_oc as radoc
    logging.getLogger('radcalnet_oc').setLevel(logging.WARNING)
    DU = 2.1415e-5
    settings = dict(sza=40., vza=10., azi=90., day_of_year=172, aot550=0.1, aot865=0.06, ang_exp=1.2,
                    aerosol_combination=[0, 0.5, 0, 0.5, 0, 0], pressure=1013.25, tcwv=2.0 * 10, tco3=300 * DU,
                    tcno2=2e-5, wind=5., wind_azi=0., glint_stats='cm_iso', water='clear')
    options = dict(gas_coupling='path_length', o2_model='lbl', rrs_extension='pure_water', solar_database='tsis')
    templates = {'clear': 'template_clear_water.nc', 'turbid': 'template_turbid_water.nc'}
    scalars = ['sza', 'day_of_year', 'aot550', 'aot865', 'ang_exp', 'pressure', 'tcwv', 'tco3', 'tcno2', 'wind']

    def water_rrs(water):
        if water == 'black':
            return xr.DataArray(np.zeros(2), coords={'wl': [350., 1150.]}, dims='wl')
        with xr.open_dataset(files('radcalnet_oc.data.template') / templates[water]) as ds:
            return ds.Rrs.isel(time=0, drop=True).load()

    def make_input(s, **sweep):
        s = {**s, **sweep}
        n = max([len(v) for v in sweep.values()], default=1)
        ds = xr.Dataset(coords={'time': pd.date_range('2026-06-21 12:00', periods=n, freq='min')})
        for name in scalars:
            ds[name] = ('time', np.broadcast_to(np.asarray(s[name], dtype=float), (n,)).copy())
        ds['day_of_year'] = ds.day_of_year.astype(int)
        waters = s['water'] if isinstance(s['water'], list) else [s['water']] * n
        rrs = [water_rrs(w) for w in waters]
        wl = np.unique(np.concatenate([r.wl.values for r in rrs]))
        ds['Rrs'] = xr.concat([r.interp(wl=wl) for r in rrs], dim=ds.time)
        return ds

    def sunglint_toa(process, s):
        db, vza, azi = process.input_db, s['vza'], s['azi']
        m = 1 / np.cos(np.radians(db.sza)) + 1 / np.cos(np.radians(vza))
        wl = process.full_wl
        tau_r = process.lut.rot.interp(wl=wl, kwargs={'fill_value': 'extrapolate'}) * db.pressure / 1013.25
        tau_a = process.lut.aot_lut.interp(aot_ref=db.aot550).interp(wl=wl, method='quadratic')
        Tdir = process.Tg_du.squeeze(drop=True) * np.exp(-(tau_r + tau_a) * m)
        Rsg = [max(radoc.Sunglint(float(sza), vza, 180. - azi).sunglint(float(w), s['wind_azi'],
                                                                       stats=s['glint_stats'])[0], 0.)
               for sza, w in zip(db.sza.values, db.wind.values)]
        Rsg = xr.DataArray(Rsg, coords={'time': db.time}, dims='time')
        return (Tdir * Rsg).reset_coords(drop=True).transpose('time', 'wl'), Rsg

    sp3 = radoc.Spectral(central_wl=np.arange(355., 2495., 1.), fwhm=3.)

    def smooth(signal):
        if isinstance(signal, xr.Dataset):
            return xr.Dataset({name: smooth(signal[name]) for name in signal.data_vars})
        out = sp3.convolve2(signal.rename('signal'), expon=2)
        return out['signal'] if isinstance(out, xr.Dataset) else out

    def simulate(s, opts=options, **sweep):
        process = radoc.Process(input_db=make_input(s, **sweep),
                                vza=xr.DataArray([s['vza']], coords={'vza': [s['vza']]}, dims='vza'),
                                azi=xr.DataArray([s['azi']], coords={'azi': [s['azi']]}, dims='azi'), **opts)
        process.execute(aerosol_combination=s['aerosol_combination'])
        db = process.radcalnet_db
        Rsg_toa, Rsg = sunglint_toa(process, s)
        if 'time' not in db.dims:
            Rsg_toa, Rsg = Rsg_toa.squeeze('time', drop=True), Rsg.squeeze('time', drop=True)
        db['Rsg_toa'], db['Rsg'] = Rsg_toa, Rsg
        db['Rtoa_sg'] = db.Rtoa + db.Rsg_toa
        db['Rw_toa'] = db.Rtoa - db.Ratm
        return db

    # 1. terms of the TOA signal, near-glint geometry
    s_glint = {**settings, 'vza': 30., 'azi': 0.}
    s_terms = {**settings, 'vza': 10., 'azi': 45.}
    db = smooth(simulate(s_terms)[['Rtoa_sg', 'Ratm', 'Rw_toa', 'Rsg_toa']]).sel(wl=slice(355, 2495))
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.8))
    for ax, rng in zip(axs, [slice(355, 1000), slice(355, 2495)]):
        d = db.sel(wl=rng)
        d.Rtoa_sg.plot(ax=ax, color='k', lw=1.4, label=r'$R^{TOA}$')
        d.Ratm.plot(ax=ax, color='navy', lw=1.1, label=r'atmosphere $T_g^{atm} R_{atm}$')
        d.Rw_toa.plot(ax=ax, color='forestgreen', lw=1.1, label=r'water $\pi R_{rs} T^{\downarrow} t^{\uparrow} T_g^{w}$')
        d.Rsg_toa.plot(ax=ax, color='orange', lw=1.1, label=r'sunglint $T_{dir} R_{sg}$')
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('TOA reflectance (-)')
        ax.set_title('')
        ax.minorticks_on()
    axs[1].set_yscale('log')
    axs[1].set_ylim(1e-5, 0.4)
    axs[1].legend(fontsize=14, loc='lower left')
    fig.suptitle(r'Clear water, AOT(550) = 0.1, SZA 40$^\circ$, VZA 10$^\circ$, relative azimuth 45$^\circ$, wind 5 m s$^{-1}$',
                 fontsize=18)
    save(fig, 'model_terms')

    # 2. gaseous coupling (SOS-ABS fitted path-length model) in the O2 and H2O bands
    cp = {c: smooth(simulate(settings, opts={**options, 'gas_coupling': c}).Rtoa_sg).sel(wl=slice(680, 1000))
          for c in ['path_length', 'decoupled']}
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.8))
    cp['decoupled'].plot(ax=axs[0], color='red', lw=1.2, label='decoupled (v1.0)')
    cp['path_length'].plot(ax=axs[0], color='navy', lw=1.2, label='path-length coupling (v1.1+)')
    axs[0].set_ylabel(r'$R^{TOA}$ (-)')
    axs[0].legend()
    (100 * (cp['path_length'] / cp['decoupled'] - 1)).plot(ax=axs[1], color='k', lw=1.2)
    axs[1].axhline(0, color='grey', lw=0.8)
    axs[1].set_ylabel(r'coupled / decoupled $-$ 1 (%)')
    for ax in axs:
        ax.set_xlabel('Wavelength (nm)')
        ax.set_title('')
        ax.minorticks_on()
    save(fig, 'model_gas_coupling')

    # 3. O2-A: line by line against REPTRAN
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for o2, color in zip(['reptran', 'lbl'], ['red', 'navy']):
        d = simulate(settings, opts={**options, 'o2_model': o2})
        d.Rtoa_sg.sel(wl=slice(755, 775)).plot(ax=ax, color=color, lw=1.0,
                                               label={'lbl': 'line by line (HITRAN)', 'reptran': 'REPTRAN'}[o2])
    ax.legend()
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel(r'$R^{TOA}$ (-)')
    ax.set_title(r'O$_2$-A band')
    ax.minorticks_on()
    save(fig, 'model_o2a')

    # 4. sunglint and wind speed (near-glint geometry)
    winds = [1, 3, 5, 8, 12]
    norm = mpl.colors.Normalize(0, 13)
    d = smooth(simulate(s_glint, wind=winds)[['Rtoa_sg', 'Ratm']]).sel(wl=slice(400, 2400))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for it, w in enumerate(winds):
        d.Rtoa_sg.isel(time=it).plot(ax=ax, color=CMAP(norm(w)), lw=1.2, label=f'{w} m s$^{{-1}}$')
        d.Ratm.isel(time=it).plot(ax=ax, color=CMAP(norm(w)), lw=1.0, ls=':')
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 0.5)
    ax.legend(title='wind', fontsize=13)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel(r'$R^{TOA}$ (solid), $T_g R_{atm}$ (dotted)')
    ax.set_title(r'VZA 30$^\circ$, glint side')
    ax.minorticks_on()
    save(fig, 'model_sunglint_wind')

    # 5. aerosol load
    aots = [0.02, 0.05, 0.1, 0.2, 0.4]
    norm = mpl.colors.LogNorm(vmin=0.02, vmax=0.4)
    d = smooth(simulate(settings, aot550=aots)[['Rtoa_sg']]).sel(wl=slice(400, 2400))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for it, a in enumerate(aots):
        d.Rtoa_sg.isel(time=it).plot(ax=ax, color=SPEC(norm(a)), lw=1.2)
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 0.3)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel(r'$R^{TOA}$ (-)')
    ax.set_title('')
    ax.minorticks_on()
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=SPEC), ax=ax, pad=0.02)
    cb.set_label('AOT(550 nm)')
    save(fig, 'model_aot')

    # 6. water types and SWIR extension of Rrs
    waters = ['clear', 'turbid', 'black']
    colors = {'clear': 'blue', 'turbid': 'orange', 'black': 'k'}
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.8))
    for w in waters:
        for ext, ls in zip(['pure_water', 'zero'], ['-', '--']):
            if w == 'black' and ext == 'zero':
                continue
            db = simulate({**settings, 'water': w}, opts={**options, 'rrs_extension': ext})
            if ext == 'pure_water':
                smooth(db.Rtoa_sg).sel(wl=slice(400, 1000)).plot(ax=axs[0], color=colors[w], lw=1.2, label=w)
            if w != 'black':
                db.Rrs.sel(wl=slice(600, 1700)).plot(ax=axs[1], color=colors[w], ls=ls, lw=1.2,
                                                     label=f'{w}, {ext}')
    axs[0].set_ylabel(r'$R^{TOA}$ (-)')
    axs[0].legend()
    axs[1].axvline(1150, color='grey', lw=1, ls=':')
    axs[1].set_yscale('log')
    axs[1].set_ylim(1e-7, 0.05)
    axs[1].set_ylabel(r'$R_{rs}$ (sr$^{-1}$)')
    axs[1].legend(fontsize=12)
    for ax in axs:
        ax.set_xlabel('Wavelength (nm)')
        ax.set_title('')
        ax.minorticks_on()
    save(fig, 'model_water')


# ---------------------------------------------------------------------------------------------- site results
def results_figures():
    # Sentinel-2: median relative difference per band, three sites (with glint, uncertain bands masked)
    fig, ax = plt.subplots(figsize=(13, 6))
    shift = {'VEIT': -0.18, 'GABU': 0., 'CORO': 0.18}
    for site, path in SITES.items():
        t = pd.read_csv(path / 'matchup_bias.csv', index_col=0)
        t = t.drop(index=[i for i in t.index if int(i) in (945,)], errors='ignore')
        x = np.arange(len(t)) + shift[site]
        col = 'simg_median_certain'
        n = int(t[f'{col}_N'].iloc[0])
        ax.errorbar(x, t[f'{col}_median_%'],
                    yerr=[t[f'{col}_median_%'] - t[f'{col}_q25_%'], t[f'{col}_q75_%'] - t[f'{col}_median_%']],
                    fmt='o', ms=8, capsize=3, color=SITE_COLORS[site], label=f'{SITE_NAMES[site]}, N = {n}')
    ax.axhline(0, color='k', lw=0.8)
    ax.axhspan(-2, 2, color='grey', alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(t)))
    ax.set_xticklabels([str(int(i)) for i in t.index])
    ax.set_xlabel('MSI band (nm)')
    ax.set_ylabel('Simulation / MSI $-$ 1 (%)')
    ax.set_ylim(-45, 15)
    ax.legend(loc='lower left')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    save(fig, 's2_bias_sites')

    # Sentinel-3: ratio OLCI / simulation per band, three sites, S3A and S3B, with u_sim
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
    for ax, (site, path) in zip(axs, SITES.items()):
        t = pd.read_csv(path / 's3_ratio.csv')
        ax.fill_between(t.wl, 1 - t['u_sim S3A %'] / 100, 1 + t['u_sim S3A %'] / 100, color='grey', alpha=0.25,
                        lw=0, label=r'$u_{sim}$ (k = 1)')
        for p, color, dx in [('S3A', 'navy', -3), ('S3B', 'red', 3)]:
            ax.errorbar(t.wl + dx, t[f'r {p}'], yerr=t[f'r {p}'] * t[f'rsd {p} %'] / 100, fmt='o', ms=7, capsize=2,
                        color=color, label=f'{p} (N = {int(t[f"N {p}"].iloc[0])})')
        ax.axhline(1, color='k', lw=0.8)
        ax.set_title(SITE_NAMES[site])
        ax.set_xlabel('OLCI band (nm)')
        ax.set_ylim(0.8, 1.6)
        ax.minorticks_on()
        ax.legend(loc='upper left', fontsize=13)
    axs[0].set_ylabel(r'$r = L_{OLCI} / L_{sim}$')
    save(fig, 's3_ratio_sites')

    # Sentinel-3: S3A - S3B per band, three sites
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for site, path in SITES.items():
        t = pd.read_csv(path / 's3_ratio.csv')
        dx = {'VEIT': -4, 'GABU': 0, 'CORO': 4}[site]
        ax.errorbar(t.wl + dx, t['S3A-S3B %'], yerr=[t['S3A-S3B %'] - t['S3A-S3B lo'], t['S3A-S3B hi'] - t['S3A-S3B %']],
                    fmt='o', ms=7, capsize=2, color=SITE_COLORS[site], label=SITE_NAMES[site])
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('OLCI band (nm)')
    ax.set_ylabel('S3A $-$ S3B (%)')
    ax.legend(fontsize=14)
    ax.minorticks_on()
    save(fig, 's3_a_minus_b')

    # uncertainty budget at nadir (VEIT), contributions per band
    t = pd.read_csv(SITES['VEIT'] / 'uncertainty_budget.csv', index_col=0)
    terms = {'u_aot550': 'AOT(550)', 'u_Rrs': r'$R_{rs}$', 'u_glint': 'sunglint model', 'u_wind': 'wind',
             'u_pressure': 'pressure', 'u_tco3': r'O$_3$', 'u_tcwv': r'H$_2$O', 'u_model': 'model gap (S2 matchups)'}
    colors = ['navy', 'forestgreen', 'orange', 'lightskyblue', 'gray', 'violet', 'blue', 'red']
    fig, ax = plt.subplots(figsize=(13, 6))
    for (k, lab), c in zip(terms.items(), colors):
        v = t[k].where(t[k] > 0)
        ax.plot(t.index, v, 'o-', color=c, lw=2 if k == 'u_model' else 1.5, ms=6, label=lab)
    ax.plot(t.index, t['u_total'], 'k-', lw=3.5, label='combined')
    ax.set_yscale('log')
    ax.set_ylim(0.005, 100)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Relative standard uncertainty (%)')
    ax.set_title('VEIT, nadir, median of 12 measurements (2020)')
    ax.legend(fontsize=14, loc='center left', bbox_to_anchor=(1.01, 0.5))
    ax.minorticks_on()
    save(fig, 'uncertainty_budget_veit')

    # combined uncertainty per sunglint level, three sites (median)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True)
    levels = ['level none', 'level low', 'level moderate', 'level high', 'level near_specular']
    lcol = dict(zip(levels, ['navy', 'lightskyblue', 'yellowgreen', 'orange', 'red']))
    for ax, (site, path) in zip(axs, SITES.items()):
        t = pd.read_csv(path / 'uncertainty_budget_flags.csv', index_col=0)
        wls = [int(c.split()[0]) for c in t.columns if c.endswith('median')]
        for lev in levels:
            if lev in t.index:
                ax.plot(wls, t.loc[lev, [f'{w} median' for w in wls]].values, 'o-', color=lcol[lev], lw=1.8,
                        label=f"{lev.split()[1].replace('_', ' ')} ({t.loc[lev, 'share_%']:.0f} %)")
        ax.set_yscale('log')
        ax.set_title(SITE_NAMES[site])
        ax.set_xlabel('Wavelength (nm)')
        ax.legend(fontsize=12, title='sunglint flag', title_fontsize=12)
        ax.minorticks_on()
    axs[0].set_ylabel(r'$u_c$ of $R^{TOA}$ (%), median')
    save(fig, 'uncertainty_flags_sites')


# --------------------------------------------------------------------------------------------------- adjacency
def adjacency_figures():
    # land (environment) term at TOA, 865 nm, 1e-3, SMART-G with the CAMS profile per month (land reflectance 0.30)
    t = pd.read_csv('/data/radcalnet/studies/adjacency/cams/land_term_cams_monthly.csv')
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.8))
    for site in ['VEIT', 'GABU', 'CORO']:
        d = t[t.code == site]
        axs[0].plot(d.month, d.cams_nadir_865, 'o-', color=SITE_COLORS[site], lw=2, label=f'{site}, nadir')
        axs[0].plot(d.month, d.cams_east_vza35_865, 's--', color=SITE_COLORS[site], lw=1.5,
                    label=f'{site}, OLCI east (VZA 35$^\\circ$)')
        axs[1].plot(d.month, 100 * d.above_2km, 'o-', color=SITE_COLORS[site], lw=2, label=site)
    axs[0].set_ylabel(r'adjacency term at 865 nm ($10^{-3}$)')
    axs[1].set_ylabel('AOT share above 2 km (%)')
    axs[0].legend(fontsize=12, ncol=2)
    axs[1].legend(fontsize=14)
    axs[0].set_ylim(0, 1.0)
    axs[1].set_ylim(0, 80)
    for ax in axs:
        ax.set_xlabel('Month')
        ax.set_xticks(range(1, 13))
    save(fig, 'adjacency_sites')


# ----------------------------------------------------------------------------------- VEIT scatter plots per band
def scatter_figures():
    """Simulation (with direct glint) against MSI per band at VEIT: same matchups as matchup_bands.png of the VEIT-U
    document (AAOT lev20, ROI, no moderate, high or near-specular glint), redrawn in the style of the deck."""
    sys.path.insert(0, str(REPO / 'scripts/radcalnet_products'))
    import statement_figures as sf
    plt.rcParams.update({**rc, 'font.serif': SERIF})   # statement_figures may change the style on import
    ds = sf.matchups(['AAOT_lev20'], 'noglint', roi=True)
    bands = [443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1610, 2190]
    norm = mpl.colors.Normalize(0, 0.3)
    fig, axs = plt.subplots(3, 4, figsize=(17, 12.2), gridspec_kw={'hspace': 0.22, 'wspace': 0.32})
    for ax, b in zip(axs.ravel(), bands):
        x, y = ds.sat_median.sel(wl=b).values, ds.simg_median.sel(wl=b).values
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, aot = x[ok], y[ok], ds.aot550.values[ok]
        order = np.argsort(aot)
        sc = ax.scatter(x[order], y[order], c=aot[order], s=28, cmap=SPEC, norm=norm, edgecolor='k',
                        linewidth=0.25, alpha=0.9, zorder=2)
        lo, hi = np.nanpercentile(np.r_[x, y], [0.5, 99.5])
        pad = 0.08 * (hi - lo)
        lim = [max(0, lo - pad), hi + pad]
        ax.plot(lim, lim, color='0.35', lw=1.3, ls='--', zorder=1, label='1:1')
        a, c = np.polyfit(x, y, 1)
        ax.plot(lim, np.polyval([a, c], lim), color='k', lw=2, zorder=3, label='regression')
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_box_aspect(1)
        ax.locator_params(nbins=4)
        ax.tick_params(labelsize=14)
        rel = 100 * np.median(y / x - 1)
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f'{b} nm', fontsize=20, pad=4)
        ax.text(0.04, 0.96, f'slope {a:.2f}\n$r$ = {r:.2f}\nbias {rel:+.1f} %\nN = {ok.sum()}'.replace('-', '−'),
                transform=ax.transAxes, ha='left', va='top', fontsize=14,
                bbox=dict(fc='w', ec='none', alpha=0.8, pad=1.5))
    axs[0, 0].legend(loc='lower right', fontsize=13, framealpha=0.9, handlelength=1.6)
    fig.supxlabel('MSI L1C TOA reflectance (ROI median)', fontsize=22, y=0.04)
    fig.supylabel('RadCalNet-OC TOA reflectance (with direct glint)', fontsize=22, x=0.06)
    cb = fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.02)
    cb.set_label('AOT(550 nm)', fontsize=20)
    cb.ax.tick_params(labelsize=15)
    save(fig, 's2_scatter_veit')
    print(f'{ds.sizes["time"]} scenes')


# ------------------------------------------------------------------------------------------ figures of the U reports
def report_figures():
    """Figures of the U documents shown in the deck, redrawn from the same data in the style of the deck:
    nadir Rrs of the VEIT products (statement_figures.fig_rrs), TOA envelope and nadir sunglint flags
    (fig_toa_envelope, fig_glint_nadir), sunglint flags and ROI of the matchups (fig_matchup_flags) and the
    recommended ROI over the 865 nm anomaly map at the three sites (roi_selection.ipynb, figure 6)."""
    import glob
    sys.path.insert(0, str(REPO / 'scripts/radcalnet_products'))
    sys.path.insert(0, str(REPO / 'scripts/s2_toa_matchup'))
    import statement_figures as sf
    import roi_selection as rs
    import radcalnet_oc as radoc
    from radcalnet_oc.coxmunk import GLINT_FLAGS
    # the imports reset the style: restore it
    plt.rcParams.update({**rc, 'font.serif': SERIF, 'font.size': 18,
                         'axes.labelsize': 20, 'legend.fontsize': 15, 'xtick.labelsize': 16, 'ytick.labelsize': 16,
                         'axes.titlesize': 19, 'axes.grid': False})
    # diverging version of the author's palette, white at zero (anomaly maps)
    div = mpl.colors.LinearSegmentedColormap.from_list('', [(0, 'navy'), (0.25, 'blue'), (0.42, 'lightskyblue'),
                                                            (0.5, 'whitesmoke'), (0.58, 'orange'), (0.75, 'red'),
                                                            (1, 'darkred')])

    # products of VEIT (lev20): one pass over the daily files
    files = sorted(glob.glob(f'{sf.ROOT}/products/v{radoc.__version__}/daily/VEIT/*/*/*/VEIT_radcalnet-oc_lev20_*.nc'))
    out = []
    for f in files:
        with xr.open_dataset(f) as ds:
            out.append(ds[['Rrs', 'chl_invrrs', 'Rtoa', 'Rtoa_glint', 'glint_flags']].load())
    db = xr.concat(out, 'time')
    t = pd.to_datetime(db.time.values)
    print(f'VEIT products: {len(files)} files, {len(t)} times')

    def envelope(ax, R, col, lab=True):
        q = R.quantile([0.05, 0.25, 0.5, 0.75, 0.95], 'time')
        ax.fill_between(R.wl, q.sel(quantile=0.05), q.sel(quantile=0.95), color='0.82', lw=0,
                        label='5-95 %' if lab else None)
        ax.fill_between(R.wl, q.sel(quantile=0.25), q.sel(quantile=0.75), color=col, alpha=0.75, lw=0,
                        label='25-75 %' if lab else None)
        ax.plot(R.wl, q.sel(quantile=0.5), color='k', lw=1.8, label='median' if lab else None)

    # Rrs and chlorophyll (slide box 9.6 x 3.5 in)
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={'width_ratios': [2.1, 1], 'wspace': 0.25})
    envelope(axs[0], 1e3 * db.Rrs.sel(wl=slice(400, 1000)), 'lightskyblue')
    axs[0].set(xlabel='Wavelength (nm)', ylabel=r'$R_{rs}$ at nadir ($10^{-3}$ sr$^{-1}$)', xlim=(400, 1000))
    axs[0].set_ylim(bottom=0)
    axs[0].set_title(f'VEIT: {len(t)} measurements, {t.min():%Y-%m} to {t.max():%Y-%m} (lev20)')
    axs[0].legend(loc='upper right', frameon=False)
    chl = db.chl_invrrs.values
    chl = chl[np.isfinite(chl) & (chl > 0)]
    axs[1].hist(np.log10(chl), bins=40, color='forestgreen', alpha=0.85)
    axs[1].set(xlabel=r'$\log_{10}$ Chl (invRrs, mg m$^{-3}$)', ylabel='Number of measurements')
    axs[1].set_title(f'median {np.median(chl):.1f} mg m$^{{-3}}$')
    save(fig, 'rrs_products_veit')

    # TOA envelope at nadir (slide box 5.9 x 3.0 in)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5), sharey=True, gridspec_kw={'wspace': 0.06})
    for ax, var, title, col in [(axs[0], 'Rtoa', 'without direct glint', 'mediumpurple'),
                                (axs[1], 'Rtoa_glint', 'with direct glint', 'orange')]:
        envelope(ax, db[var], col)
        ax.set(yscale='log', ylim=(1e-4, 0.4), xlabel='Wavelength (nm)', title=title, xticks=[500, 1500, 2500])
        ax.legend(loc='upper right', frameon=False, fontsize=16, handlelength=1.2)
    axs[0].set_ylabel('TOA reflectance (nadir)')
    save(fig, 'toa_envelope_veit')

    # sunglint flags at nadir per month (slide box 3.9 x 3.0 in)
    f = db.glint_flags.astype(int)
    df = pd.DataFrame({k: ((f & GLINT_FLAGS[f'glint_{k}']) > 0).values
                       for k in ('low', 'moderate', 'high', 'near_specular')})
    df['removed'] = df.moderate | df.near_specular
    df['month'] = t.month
    g = 100 * df.groupby('month').mean()
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for col, c, lab in [('low', 'forestgreen', 'low'), ('moderate', 'orange', 'moderate'), ('high', 'red', 'high'),
                        ('near_specular', 'blue', 'near specular'), ('removed', 'k', 'removed (filter)')]:
        ax.plot(g.index, g[col], 'o-', color=c, lw=3 if col == 'removed' else 1.8, ms=7, label=lab)
    ax.set(xticks=range(1, 13, 2), xlabel='Month', ylabel='Times flagged (%)', ylim=(-3, 103))
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=15, frameon=False,
              title=f'VEIT, nadir view, {len(t)} times', title_fontsize=17, columnspacing=0.8, handlelength=1.4,
              handletextpad=0.4)
    save(fig, 'glint_nadir_veit')
    del db, out

    # sunglint flags and ROI of the S2 matchups at VEIT (slide box 5.3 x 3.4 in)
    cases = [('1.2 km box, angle > 30° (previous)', 'angle30', False, False, 'gray'),
             ('ROI, angle > 30°', 'angle30', True, False, 'lightskyblue'),
             ('ROI, no high glint, masked', 'nohigh', True, True, 'forestgreen'),
             ('ROI, no moderate+ glint', 'noglint', True, False, 'orange'),
             ('ROI, no moderate+ glint, masked', 'noglint', True, True, 'navy')]
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True, gridspec_kw={'hspace': 0.08,
                                                                            'height_ratios': [1.6, 1]})
    nb = len(sf.BANDS)
    for i, (label, sel, roi, mask, c) in enumerate(cases):
        ds = sf.matchups(['AAOT_lev20'], sel, roi)
        st = sf.rel_stats(ds, mask_uncertain=mask)
        x = np.arange(nb) + 0.13 * (i - 2)
        axs[0].errorbar(x, st['median_%'], yerr=[st['median_%'] - st['q25_%'], st['q75_%'] - st['median_%']],
                        fmt='o', ms=6, color=c, capsize=2, lw=1.5, label=f'{label} (N = {ds.sizes["time"]})')
        axs[1].plot(x, st['rsd_%'], 'o', ms=7, color=c)
    axs[0].axhline(0, color='k', lw=0.8)
    axs[0].set(ylim=(-75, 22), ylabel='Sim. / MSI − 1 (%)')
    axs[0].legend(loc='lower left', fontsize=15, framealpha=0.9, handletextpad=0.2, borderpad=0.3,
                  title='masked: glint_uncertain bands; angle: glint angle', title_fontsize=13)
    axs[1].set(yscale='log', ylabel='Robust SD (%)', xlabel='MSI band (nm)', xticks=range(nb))
    axs[1].set_xticklabels(sf.BANDS, fontsize=15, rotation=45)
    for ax in axs:
        ax.grid(alpha=0.3)
    save(fig, 'matchup_flags_veit')

    # recommended ROI over the median 865 nm anomaly (slide box 4.4 x 3.4 in): 2 x 2 grid, colour bar in the 4th cell
    roi = {v['code']: v for v in [dict(code='VEIT', half=200, buffer=100), dict(code='GABU', half=200, buffer=100),
                                  dict(code='CORO', half=300, buffer=100)]}
    fig, axs = plt.subplots(2, 2, figsize=(10, 9.6), gridspec_kw={'hspace': 0.28, 'wspace': 0.12})
    for ax, code in zip(axs.ravel(), roi):
        d = rs.load_window(code)
        struct = rs.structures_from_frequency(rs.structure_frequency(d))[0]
        an = rs.anomaly(d, rs.far_field(d, rs.distance_to(struct) <= 100), 865).median('scene')
        ext = [d.x.min() - 10, d.x.max() + 10, d.y.min() - 10, d.y.max() + 10]
        im = ax.imshow(1e3 * an.values, extent=ext, origin='upper', cmap=div, vmin=-1, vmax=1)
        k = roi[code]
        m = rs.roi_mask(d, 'square', k['half'], 0, struct, k['buffer'])
        ax.contour(d.x, d.y, m.values.astype(float), [0.5], colors='forestgreen', linewidths=2.5)
        ax.contour(d.x, d.y, struct.values.astype(float), [0.5], colors='k', linewidths=1.5)
        ax.add_patch(plt.Rectangle((-600, -600), 1200, 1200, fill=False, ls='--', color='k', lw=1.5))
        ax.plot(0, 0, 'k+', ms=14, mew=2.5)
        ax.set(xlim=(-700, 700), ylim=(-700, 700), xticks=[-600, 0, 600], yticks=[-600, 0, 600])
        ax.set_title(f'{code}: {2 * k["half"]} m square', fontsize=24)
        ax.tick_params(labelsize=20)
        print(code, d.sizes['scene'], 'scenes')
    cax = axs[1, 1]
    cax.axis('off')
    cb = fig.colorbar(im, ax=cax, orientation='horizontal', fraction=0.12, pad=0, anchor=(0.5, 1.0))
    cb.set_label('anomaly at 865 nm\n($10^{-3}$, median)', fontsize=22)
    cb.ax.tick_params(labelsize=18)
    cax.text(0.5, 0.38, 'green: ROI\n(platform + 100 m out)\ndashed: 1.2 km box\n+: AERONET-OC',
             transform=cax.transAxes, ha='center', va='center', fontsize=21, linespacing=1.3)
    fig.supxlabel('x (m, east)', fontsize=22, y=0.04, x=0.3)
    fig.supylabel('y (m, north)', fontsize=22, x=0.01)
    save(fig, 'roi_sites')


def rgb_figures():
    """Sentinel-2 RGB of the three sites (site_rgb.py, figures s2_<code>_rgb.jpg of the U documents) with the
    labels enlarged and shortened for slide 14 (images shown 4.4-4.6 inches wide)."""
    sys.path.insert(0, str(REPO / 'scripts/radcalnet_products'))
    import site_rgb
    plt.rcParams.update({**rc, 'font.serif': SERIF})
    for code in ('VEIT', 'GABU', 'CORO'):
        site_rgb.plot_site(code, site_rgb.SITES[code]['date'], OUT / f's2_{code.lower()}_rgb.jpg', fs=2.4, short=True)


if __name__ == '__main__':
    if 'scatter' in sys.argv[1:]:
        scatter_figures()
    if 'report' in sys.argv[1:]:
        report_figures()
    if 'rgb' in sys.argv[1:]:
        rgb_figures()
    todo = [a for a in sys.argv[1:] if a not in ('scatter', 'report', 'rgb')] if sys.argv[1:] else \
        ['model', 'results', 'adjacency']
    if 'results' in todo:
        results_figures()
    if 'adjacency' in todo:
        adjacency_figures()
    if 'model' in todo:
        model_figures()
