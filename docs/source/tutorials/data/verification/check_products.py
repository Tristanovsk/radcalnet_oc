'''
Compare RadCalNet-OC products with the reference products of the verification kit.

Usage::

    python check_products.py <your output folder> [reference folder]

It needs only numpy, pandas and xarray (not radcalnet_oc), so it also checks products made by another
implementation, as long as they follow the same file tree, file names, variable names and units.

Checks:

1. the same files in ``daily`` and ``daily_glint_filtered`` (a day whose measurements are all removed by the
   sunglint filter has no file in ``daily_glint_filtered``);
2. in each file, the same measurement times;
3. for each variable of the reference: present, same shape, and values within the tolerance
   ``|yours - reference| <= absolute + relative * |reference|`` (NaN at the same places); the flags must be equal.

Prints one line per file and one per variable (largest difference over all the files, number of values out of
tolerance) and ends with PASSED or FAILED; exit code 0 if passed, 1 otherwise.
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'reference'
FOLDERS = ('daily', 'daily_glint_filtered')

#: (absolute, relative) tolerance per variable; variables not listed: DEFAULT
TOLERANCES = {
    # TOA, atmospheric path, sunglint reflectances and their uncertainty (-)
    'Rtoa': (1e-5, 1e-3), 'Rtoa_glint': (1e-5, 1e-3), 'Ratm': (1e-5, 1e-3), 'Rglint': (1e-5, 1e-3),
    'Rglint_unc': (1e-5, 1e-3),
    # water reflectance (sr-1)
    'Rrs': (1e-6, 1e-3),
    # irradiances (W m-2 nm-1 or mW m-2 nm-1)
    'Ed': (0., 1e-4), 'E0': (0., 1e-4),
    # aerosol mixture (fractions of the 6 models)
    'aerosol_combination': (1e-3, 0.),
    # geometry and sunglint (deg, -)
    'glint_angle': (1e-3, 0.), 'glint_fraction': (1e-6, 1e-3), 'glint_unc_rel': (1e-4, 1e-3),
    # outputs of the invRrs fit (fitted parameters: less stable than the reflectances)
    'chl_invrrs': (0., 1e-2), 'spm_norm_invrrs': (2e-3, 1e-2), 'rmsd_invrrs': (1e-7, 1e-2), 'bbp_nir': (1e-6, 1e-2),
}
DEFAULT = (1e-6, 1e-4)
#: integer flags: must be equal
EXACT = ('glint_flags', 'glint_uncertain')


def _files(root):
    return {str(p.relative_to(root)) for folder in FOLDERS for p in (root / folder).rglob('*.nc')}


def _compare(name, yours, ref):
    '''One row of the report for variable ``name``.'''
    if name not in yours:
        return dict(variable=name, status='FAIL', detail='missing')
    a, b = yours[name], ref[name]
    if a.dims != b.dims or a.shape != b.shape:
        return dict(variable=name, status='FAIL', detail=f'shape {dict(a.sizes)} instead of {dict(b.sizes)}')
    a, b = np.asarray(a.values, dtype=float), np.asarray(b.values, dtype=float)
    if name in EXACT:
        n = int(np.sum(a != b))
        return dict(variable=name, status='PASS' if n == 0 else 'FAIL', max_abs_diff=float(np.nanmax(np.abs(a - b)))
                    if a.size else 0., tolerance='equal', n_bad=n, detail=f'{n} value(s) differ' if n else '')
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return dict(variable=name, status='FAIL', detail='NaN at other places')
    atol, rtol = TOLERANCES.get(name, DEFAULT)
    diff = np.abs(a - b)
    bad = diff > atol + rtol * np.abs(b)
    n = int(np.nansum(bad))
    return dict(variable=name, status='PASS' if n == 0 else 'FAIL',
                max_abs_diff=float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.,
                tolerance=f'{atol:g} + {rtol:g} x |ref|', n_bad=n,
                detail=f'{n} value(s) out of tolerance' if n else '')


def check(yours, reference=REFERENCE, verbose=True):
    '''
    Compare the products of folder ``yours`` with those of ``reference``.

    :return: (passed, report): bool and :py:class:`pandas.DataFrame` with one row per check
    '''
    yours, reference = Path(yours), Path(reference)
    rows = []
    ref_files, your_files = _files(reference), _files(yours)
    for f in sorted(ref_files - your_files):
        rows.append(dict(file=f, variable='(file)', status='FAIL', detail='missing'))
    for f in sorted(your_files - ref_files):
        rows.append(dict(file=f, variable='(file)', status='FAIL', detail='not in the reference'))
    for f in sorted(ref_files & your_files):
        with xr.open_dataset(reference / f) as ref, xr.open_dataset(yours / f) as ds:
            same_times = ds.sizes.get('time') == ref.sizes.get('time') and np.array_equal(ds.time.values,
                                                                                          ref.time.values)
            rows.append(dict(file=f, variable='(times)', status='PASS' if same_times else 'FAIL',
                             detail=f'{ref.sizes["time"]} measurement(s)' if same_times else
                             f'{ds.sizes.get("time")} measurement(s) instead of {ref.sizes["time"]}'))
            if not same_times:
                continue
            for name in ref.data_vars:
                rows.append(dict(file=f, **_compare(name, ds, ref)))
    report = pd.DataFrame(rows, columns=['file', 'variable', 'status', 'max_abs_diff', 'tolerance', 'n_bad',
                                         'detail'])
    passed = bool(len(report)) and (report.status == 'PASS').all()
    if verbose:
        # one line per file check, and per variable over all the files (largest difference)
        files = report[report.variable.isin(['(file)', '(times)'])]
        per_var = (report[~report.variable.isin(['(file)', '(times)'])]
                   .groupby('variable', sort=False)
                   .agg(status=('status', lambda s: 'PASS' if (s == 'PASS').all() else 'FAIL'),
                        max_abs_diff=('max_abs_diff', 'max'), tolerance=('tolerance', 'first'),
                        values_out=('n_bad', 'sum')))
        per_var['values_out'] = per_var['values_out'].astype(int)
        with pd.option_context('display.max_rows', None, 'display.width', 160, 'display.max_colwidth', 60):
            print(files[['file', 'variable', 'status', 'detail']].to_string(index=False))
            print()
            print(per_var.to_string())
        print('\nPASSED' if passed else '\nFAILED')
    return passed, report


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    ok, _ = check(*sys.argv[1:3])
    sys.exit(0 if ok else 1)
