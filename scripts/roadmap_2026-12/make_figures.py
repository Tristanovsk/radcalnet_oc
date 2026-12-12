"""
Figures of the roadmap "RadCalNet-OC and the package family: consistency, version updates and reprocessing"
(reports/roadmap_2026-12, Overleaf project 6b1877b7ce219711a3ef2910). Style of the author: Times, large fonts,
the navy-to-red colormap.

    python make_figures.py [activity] [duplication] [collect]

activity:    commits per month and release tags of the active packages in 2026 (git history of ~/.../work/git)
duplication: copies of the shared auxiliary data across the repositories (md5 of the files found by name)
collect:     figures reused from the WG deck (7 Dec. 2026), the GRS 2027 roadmap report, hGRS and the validation
             report, copied into figures/ (prefix of the source)
"""
import hashlib
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral"]
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": SERIF, 'font.size': 16,
                     'axes.labelsize': 17, 'legend.fontsize': 13, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
                     'axes.titlesize': 17, 'savefig.dpi': 200})
CMAP = mpl.colors.LinearSegmentedColormap.from_list("", ['navy', "blue", 'lightskyblue', 'gray', 'yellowgreen',
                                                         'forestgreen', 'orange', 'red'])
GIT = Path('/home/harmel/Dropbox/Dropbox/work/git')
OUT = Path(__file__).resolve().parents[2] / 'reports/roadmap_2026-12/figures'
OUT.mkdir(parents=True, exist_ok=True)

#: active packages (commits in 2026), grouped by family; colour of the family
FAMILIES = {
    'radiative transfer and physics': ('navy', ['vrtc/radcalnet_oc', 'vrtc/RadiativeTransferCode-SOS', 'vrtc/coxmunk',
                                                'vrtc/invRrs', 'vrtc/mie_perso', 'vrtc/mopsmap_tbx',
                                                'vrtc/RTxploitation']),
    'satellite processing (GRS)': ('forestgreen', ['satellite_app/grs', 'satellite_app/GRSdriver',
                                                   'satellite_app/grstbx', 'satellite_app/GRSl2bgen',
                                                   'satellite_app/hgrs', 'satellite_app/GRSshallowat',
                                                   'satellite_app/S3FLEX_ACaqua', 'satellite_app/trishna_tbx']),
    'in situ and laboratory': ('orange', ['insitu_app/aqua3cs', 'aeronet_oc_db', 'insitu_app/aeronet_visu',
                                          'insitu_app/surface_sky_radiance_ratio', 'laboratory/hablab_tbx']),
}
LABEL = {'RadiativeTransferCode-SOS': 'SOS-ABS', 'surface_sky_radiance_ratio': 'surface_sky_ratio'}


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    plt.close(fig)
    print('written', OUT / f'{name}.pdf')


def git(repo, *args):
    return subprocess.run(['git', '-C', str(GIT / repo), *args], capture_output=True, text=True).stdout.split('\n')


def activity():
    """Commits per month (all branches) and release tags of 2026, one row per package."""
    rows, tags = [], []
    for fam, (col, repos) in FAMILIES.items():
        for r in repos:
            n = Path(r).name
            for d in git(r, 'log', '--all', '--since=2026-01-01', '--format=%cs'):
                if d:
                    rows.append((fam, n, d))
            for line in git(r, 'for-each-ref', '--format=%(creatordate:short) %(refname:short)', 'refs/tags'):
                if line and line[:10] >= '2026-01-01':
                    tags.append((n, line[:10], line[11:]))
    c = pd.DataFrame(rows, columns=['family', 'repo', 'date'])
    c['month'] = pd.to_datetime(c.date).dt.to_period('M')
    t = pd.DataFrame(tags, columns=['repo', 'date', 'tag'])
    t['date'] = pd.to_datetime(t.date)
    order = [Path(r).name for _, (_, rr) in FAMILIES.items() for r in rr]
    months = pd.period_range('2026-01', '2026-12', freq='M')
    m = c.groupby(['repo', 'month']).size().unstack(fill_value=0).reindex(index=order, columns=months, fill_value=0)

    fig, ax = plt.subplots(figsize=(13, 8.2))
    norm = mpl.colors.LogNorm(1, max(2, m.values.max()))
    cmap = mpl.colors.LinearSegmentedColormap.from_list('', ['whitesmoke', 'lightskyblue', 'blue', 'navy'])
    im = ax.imshow(np.ma.masked_equal(m.values, 0), aspect='auto', cmap=cmap, norm=norm,
                   extent=[-0.5, 11.5, len(order) - 0.5, -0.5], interpolation='none')
    for i, n in enumerate(order):
        tt = t[t.repo == n]
        x = (tt.date.dt.month - 1) + (tt.date.dt.day - 1) / 31. - 0.5
        ax.plot(x, np.full(len(x), i), 'v', color='red', mec='k', mew=0.5, ms=9, zorder=3,
                label='release tag' if i == 0 else None)
        ax.text(11.65, i, f'{m.loc[n].sum():d}', va='center', fontsize=13)
    ax.text(11.65, -1.0, 'commits', fontsize=13, ha='left', va='center')
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL.get(n, n) for n in order])
    for lab, n in zip(ax.get_yticklabels(), order):
        fam = [f for f, (_, rr) in FAMILIES.items() if any(Path(r).name == n for r in rr)][0]
        lab.set_color(FAMILIES[fam][0])
    ax.set_xticks(range(12))
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    b = 0
    for fam, (col, rr) in FAMILIES.items():
        b += len(rr)
        if b < len(order):
            ax.axhline(b - 0.5, color='k', lw=1)
    cb = fig.colorbar(im, ax=ax, pad=0.08, shrink=0.8)
    cb.set_label('commits per month (all branches)')
    ax.legend(loc='lower left', framealpha=0.95)
    ax.set_title(f'2026: {len(c)} commits and {len(t)} release tags in {len(order)} active packages')
    save(fig, 'activity_2026')
    t.to_csv(OUT / 'tags_2026.csv', index=False)


ACTIVE = {Path(r).name for _, rr in FAMILIES.values() for r in rr}

#: shared auxiliary data: file name -> label
ASSETS = {'Thuillier_2003_0.3nm.dat': 'solar spectrum Thuillier 2003',
          'rayleigh_bodhaine.txt': 'Rayleigh optical thickness (Bodhaine)',
          'lut_abs_opt_thickness_normalized.nc': 'gas absorption LUT',
          'water_vapor_transmittance.nc': 'water-vapour transmittance LUT',
          'o2_lbl_tau.nc': 'O$_2$ line-by-line optical thickness',
          'transmittance_lut_opac_wind_v3.nc': 'diffuse transmittance LUT (OPAC, v3)',
          'transmittance_downward_irradiance.nc': 'transmittance of the downward irradiance',
          'water_coef.txt': 'pure-water coefficients'}
SKIP = ('/.git/', '/build/', '/dist/', 'site-packages', '/grs_test/', '/grs_v3.1.1/', '/fr2030_grs/',
        '/GRSmultimission/', '_old/', '/trios_borges/')


def duplication():
    """Matrix asset x repository: number of copies, the colour coding the content (md5) of each copy."""
    found = defaultdict(list)
    legacy = defaultdict(int)
    for name in ASSETS:
        out = subprocess.run(['find', str(GIT), '-name', '.git', '-prune', '-o', '-name', name, '-print'],
                             capture_output=True, text=True).stdout.split()
        for f in out:
            if any(s in f for s in SKIP):
                continue
            rel = Path(f).relative_to(GIT)
            repo = rel.parts[1] if rel.parts[0] in ('vrtc', 'satellite_app', 'insitu_app', 'laboratory') \
                else rel.parts[0]
            if repo not in ACTIVE:
                legacy[name] += 1
                continue
            raw = Path(f).read_bytes()
            md5 = hashlib.md5(b''.join(raw.split())).hexdigest()[:6] \
                if name.endswith(('.txt', '.dat', '.csv')) else hashlib.md5(raw).hexdigest()[:6]
            found[name].append((repo, md5, str(rel)))
    repos = sorted({r for v in found.values() for r, _, _ in v}, key=str.lower)
    assets = [a for a in ASSETS if found[a]]
    fig, ax = plt.subplots(figsize=(13, 0.62 * len(assets) + 2.6))
    pal = ['navy', 'red', 'forestgreen', 'orange']
    rows = []
    for i, a in enumerate(assets):
        variants = list(dict.fromkeys(md5 for _, md5, _ in found[a]))
        for j, r in enumerate(repos):
            cp = [md5 for rr, md5, _ in found[a] if rr == r]
            if cp:
                ax.scatter(j, i, s=260 + 120 * (len(cp) - 1), color=pal[variants.index(cp[0]) % 4], edgecolor='k',
                           zorder=3)
                if len(cp) > 1:
                    ax.text(j, i, str(len(cp)), color='w', ha='center', va='center', fontsize=11, zorder=4)
        rows += [(a, r, m, p) for r, m, p in found[a]]
        ax.text(len(repos) - 0.4, i, f'{len(found[a])} copies' + (f' (+{legacy[a]} legacy)' if legacy[a] else '')
                + (f', {len(variants)} versions' if len(variants) > 1 else ''), va='center', fontsize=13)
    ax.set_yticks(range(len(assets)))
    ax.set_yticklabels([ASSETS[a] for a in assets])
    ax.set_xticks(range(len(repos)))
    ax.set_xticklabels([LABEL.get(r, r) for r in repos], rotation=55, ha='right')
    ax.set_xlim(-0.6, len(repos) - 0.5)
    ax.set_ylim(len(assets) - 0.5, -0.5)
    ax.grid(color='0.85', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title('Auxiliary data of the forward model copied in the active packages\n'
                 '(number: copies inside the package; legacy: inactive repositories)', fontsize=15)
    save(fig, 'duplication_matrix')
    pd.DataFrame(rows, columns=['file', 'repo', 'md5', 'path']).to_csv(OUT / 'duplication.csv', index=False)


#: figures reused from other documents: source -> name in figures/
REUSED = {
    '/home/harmel/Gdrive/radcalnet/presentation/wg_20261207/figures': [
        's2_bias_sites.png', 's3_ratio_sites.png', 'uncertainty_flags_sites.png', 'adjacency_sites.png',
        'model_terms.png', 'model_gas_coupling.png', 'model_sunglint_wind.png'],
    str(GIT / 'satellite_app/grs/report/grs_roadmap_2027_report/figures'): [
        'environment_function.png', 'hypernets_metrics_by_band.png', 'spatial_profiles_all.png',
        'stray_kernel_coast.png'],
    str(GIT / 'satellite_app/hgrs/fig'): ['readme_closure.png'],
    str(GIT / 'vrtc/radcalnet_oc/reports/validation_roadmap_2026-11/figures'): ['s2_residual_budget.png'],
}
PREFIX = {'wg_20261207': 'wg_', 'grs_roadmap_2027_report': 'grs_', 'fig': 'hgrs_', 'validation_roadmap_2026-11': 'val_'}


def collect():
    import shutil
    for src, names in REUSED.items():
        pre = PREFIX[Path(src).parent.name if Path(src).name in ('figures',) else Path(src).name]
        for n in names:
            shutil.copy2(Path(src) / n, OUT / f'{pre}{n}')
            print('copied', OUT / f'{pre}{n}')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['activity', 'duplication', 'collect']
    if 'activity' in todo:
        activity()
    if 'duplication' in todo:
        duplication()
    if 'collect' in todo:
        collect()
