"""Verification kit of the RadCalNet-OC products (docs/source/tutorials/data/verification): consistency of the
reference products, the checker, and the end-to-end run (with the full TOA LUT and invRrs 1.6.2 only)."""

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from radcalnet_oc import config, products
from radcalnet_oc.reconstruction import invrrs_version

from conftest import FULL_LUT, requires_full_lut

KIT = Path(__file__).parents[1] / 'docs/source/tutorials/data/verification'
REFERENCE = KIT / 'reference'
pytestmark = pytest.mark.skipif(not KIT.exists(), reason='verification kit not available')


def _load(name):
    spec = importlib.util.spec_from_file_location(f'kit_{name}', KIT / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def check():
    return _load('check_products').check


def test_reference_masking():
    """The glint-filtered copy of the reference is the daily file without glint_moderate / glint_near_specular, and
    each day of the kit is one case: all kept, some removed, all removed (no file)."""
    with xr.open_dataset(KIT / 'input' / 'VEIT_lev20_verification_input.nc') as inputs:
        times = inputs.time.values
    kept = []
    for f in sorted((REFERENCE / 'daily').rglob('*.nc')):
        with xr.open_dataset(f) as day:
            assert np.isin(day.time.values, times).all()
            assert set(day.coords) == {'time', 'wl', 'model', 'sza', 'vza', 'aot_ref'}
            ok = (day.glint_flags.astype(int) & 10).values == 0
            np.testing.assert_array_equal(ok, products.glint_ok(day).values)
            filtered = Path(str(f).replace('/daily/', '/daily_glint_filtered/'))
            assert filtered.exists() == ok.any()
            if ok.any():
                with xr.open_dataset(filtered) as sub:
                    np.testing.assert_array_equal(sub.time.values, day.time.values[ok])
            kept.append((ok.sum(), ok.size))
    assert kept == [(10, 10), (1, 7), (0, 10)]


def test_checker(check, tmp_path):
    passed, report = check(REFERENCE, verbose=False)
    assert passed and (report.status == 'PASS').all()

    # no sunglint masking: an extra file and wrong times
    wrong = tmp_path / 'no_masking'
    shutil.copytree(REFERENCE / 'daily', wrong / 'daily')
    shutil.copytree(REFERENCE / 'daily', wrong / 'daily_glint_filtered')
    passed, report = check(wrong, verbose=False)
    failed = report[report.status == 'FAIL']
    assert not passed and set(failed.variable) == {'(file)', '(times)'}

    # Rtoa_glint changed within, then beyond the tolerance (1e-5 + 0.1 %)
    for delta, expected in [(5e-6, True), (1e-3, False)]:
        out = tmp_path / f'shifted_{delta:g}'
        shutil.copytree(REFERENCE, out)
        f = next((out / 'daily').rglob('*_20250310_*.nc'))
        with xr.open_dataset(f) as ds:
            ds = ds.load()
        ds['Rtoa_glint'] = ds.Rtoa_glint + np.float32(delta)
        ds.to_netcdf(f)
        passed, report = check(out, verbose=False)
        assert passed == expected
        if not expected:
            assert set(report[report.status == 'FAIL'].variable) == {'Rtoa_glint'}


@requires_full_lut
def test_kit_end_to_end(check, tmp_path, monkeypatch):
    """The chain run on the kit input gives the reference products (versions of the reference: invRrs 1.6.2)."""
    if not invrrs_version().startswith('1.6.2'):
        pytest.skip(f'the reference is made with invRrs 1.6.2 (installed: {invrrs_version()})')
    monkeypatch.setenv('RADCALNET_OC_DATA_ROOT', str(Path(FULL_LUT).parent))
    config.load_config.cache_clear()
    run_chain = _load('run_chain')
    run_chain.run(run_chain.INPUT, tmp_path / 'products')
    passed, report = check(tmp_path / 'products', verbose=False)
    for f in (tmp_path / 'products').rglob('*.nc'):
        with xr.open_dataset(f) as new, xr.open_dataset(REFERENCE / f.relative_to(tmp_path / 'products')) as ref:
            assert set(new.coords) == set(ref.coords) and set(new.data_vars) == set(ref.data_vars)
    assert passed, report[report.status == 'FAIL']
