"""Processing chain and command line, on the templates of the package with the light TOA LUT."""

from importlib.resources import files

import numpy as np
import pytest
import xarray as xr

import radcalnet_oc
from radcalnet_oc import Process, run
from radcalnet_oc.config import LUT_FILE_BACKUP

from conftest import angles

TEMPLATES = files('radcalnet_oc.data.template')
CLEAR_WATER = TEMPLATES / 'template_clear_water.nc'
TURBID_WATER = TEMPLATES / 'template_turbid_water.nc'


@pytest.fixture(scope='module')
def clear_water():
    """Process run once on the clear-water template, two viewing angles, one azimuth."""
    process = Process(vza=angles('vza', [0., 10.]), azi=angles('azi', [90.]))
    process.execute()
    return process


@pytest.fixture(scope='module')
def clear_water_reptran():
    """As clear_water, with the REPTRAN O2 absorption (default before version 1.1)."""
    process = Process(vza=angles('vza', [0., 10.]), azi=angles('azi', [90.]), o2_model='reptran')
    process.execute()
    return process


def test_light_lut_in_use(clear_water):
    assert clear_water.lut.lut_file == LUT_FILE_BACKUP


def test_output_content(clear_water):
    db = clear_water.radcalnet_db
    for name in ['Rtoa', 'Ratm', 'Ed', 'E0', 'Rrs', 'D2', 'aerosol_combination',
                 'tcwv', 'tco3', 'tcno2', 'pressure', 'aot550']:
        assert name in db, name
    assert db.sizes['vza'] == 2 and db.sizes['time'] == 50
    assert 'sza' in db.coords
    assert db.Rtoa.attrs['unit'] == '-'


def test_provenance(clear_water):
    """The settings of the simulation are written as attributes of the output."""
    attrs = clear_water.radcalnet_db.attrs
    assert attrs['radcalnet_oc_version'].startswith(radcalnet_oc.__version__)
    assert attrs['o2_model'] == 'lbl' and attrs['gas_coupling'] == 'path_length'
    assert attrs['gas_coupling_table'] == 'gas_coupling_ppld_h2o700.csv'
    assert attrs['rrs_extension'] == 'pure_water' and attrs['solar_database'] == 'tsis'
    assert attrs['rayleigh_pressure'] == 1
    assert attrs['default_wind'] == 2.
    assert attrs['toa_lut'] == 'toa_lut_opac_ultra_light.nc'
    assert attrs['toa_lut_doi'].startswith('none')


def test_provenance_decoupled():
    process = Process(input_db=xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2)), gas_coupling='decoupled',
                      o2_model='reptran')
    process.execute()
    attrs = process.radcalnet_db.attrs
    assert attrs['gas_coupling'] == 'decoupled' and attrs['gas_coupling_table'] == 'none'
    assert attrs['o2_model'] == 'reptran'


def test_solar_database_thuillier2003():
    '''Thuillier (2003) composite as F0: same TOA reflectance as TSIS-1, irradiances of the composite
    (up to 2397.5 nm, NaN beyond as for the ATLAS3 spectrum).'''
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2))
    out = {}
    for name in ['tsis', 'thuillier2003']:
        process = Process(input_db=input_db, solar_database=name)
        process.execute()
        out[name] = process.radcalnet_db
    db = out['thuillier2003']
    assert db.attrs['solar_database'] == 'thuillier2003'
    swir = db.wl < 2397
    assert np.isfinite(db.E0.where(swir, drop=True)).all()
    xr.testing.assert_allclose(db.Rtoa.where(swir, drop=True), out['tsis'].Rtoa.where(swir, drop=True), rtol=1e-10)
    # band-averaged irradiance 1000-1300 nm: Thuillier 2003 about 2 % above TSIS-1
    ratio = (db.E0 / out['tsis'].E0).sel(wl=slice(1000, 1300)).mean()
    assert float(ratio) == pytest.approx(1.02, abs=0.02)


def test_wind_default(clear_water):
    """Without wind speed in the input, the default of the configuration (2 m s-1) is used."""
    np.testing.assert_array_equal(clear_water.radcalnet_db.wind, 2.)


def test_wind_from_input(clear_water):
    """The wind speed of the input is used, measurement by measurement (missing values: default)."""
    input_db = clear_water.input_db.isel(time=slice(0, 3)).copy()
    input_db['wind'] = ('time', [2., 8., np.nan])
    process = Process(input_db=input_db, vza=angles('vza', [0., 10.]), azi=angles('azi', [90.]))
    process.execute()
    db = process.radcalnet_db
    np.testing.assert_array_equal(db.wind, [2., 8., 2.])
    ref = clear_water.radcalnet_db.isel(time=slice(0, 3))
    np.testing.assert_allclose(db.Ratm.isel(time=[0, 2]), ref.Ratm.isel(time=[0, 2]), rtol=1e-6)
    assert not np.allclose(db.Ratm.isel(time=1), ref.Ratm.isel(time=1))


def test_rrs_extension():
    """Turbid water: Rrs extended beyond the input (1150 nm) with the pure-water model; unchanged inside the
    range of the input and zero beyond it with rrs_extension='zero'."""
    kwargs = dict(input_db=xr.open_dataset(TURBID_WATER).isel(time=slice(0, 2)),
                  vza=angles('vza', [0.]), azi=angles('azi', [90.]))
    zero = Process(rrs_extension='zero', **kwargs)
    zero.execute()
    process = Process(**kwargs)
    assert process.rrs_extension == 'pure_water'
    process.execute()
    db, dbz = process.radcalnet_db, zero.radcalnet_db
    vnir, swir = dict(wl=slice(350, 1140)), dict(wl=slice(1160, 2500))
    np.testing.assert_allclose(db.Rtoa.sel(**vnir), dbz.Rtoa.sel(**vnir))
    assert float(abs(dbz.Rrs.sel(**swir)).max()) == 0 and (db.Rrs.sel(**swir) > 0).all()
    assert (db.Rtoa.sel(wl=1240, method='nearest') > dbz.Rtoa.sel(wl=1240, method='nearest')).all()
    assert (db.bbp_nir > 0).all() and 'bbp_nir' not in dbz
    with pytest.raises(ValueError):
        Process(rrs_extension='linear', **kwargs)


def test_output_values(clear_water):
    db = clear_water.radcalnet_db.sel(wl=slice(400, 900))
    for name in ['Rtoa', 'Ratm', 'Ed', 'E0']:
        assert np.isfinite(db[name]).all(), name
    assert (db.Rtoa > 0).all() and (db.Rtoa < 1).all()
    # the water-leaving signal adds to the atmosphere signal
    assert (db.Rtoa >= db.Ratm).all()
    # the irradiance is attenuated by the atmosphere
    assert (db.Ed <= db.E0).all()
    # Rayleigh and aerosol path reflectance decreases from the blue to the near infrared
    assert (db.Ratm.sel(wl=443, method='nearest') > db.Ratm.sel(wl=865, method='nearest')).all()


def test_two_way_gaseous_transmittance(clear_water_reptran):
    """With the REPTRAN table, the Sun-surface-sensor transmittance is the product of the one-way ones."""
    p = clear_water_reptran
    product = p.Tg_d * p.Tg_u
    np.testing.assert_allclose(p.Tg_du.transpose(*product.dims), product, rtol=1e-10, atol=1e-14)


def test_o2_line_by_line(clear_water, clear_water_reptran):
    """Line-by-line O2 (default): same signal outside the O2 bands, shallower bands than with REPTRAN."""
    lbl, rep = clear_water.radcalnet_db, clear_water_reptran.radcalnet_db
    assert clear_water.gas_trans.o2_model == 'lbl'
    assert clear_water_reptran.gas_trans.o2_model == 'reptran'
    for lo, hi in [(400, 680), (705, 750), (780, 900)]:
        np.testing.assert_allclose(lbl.Rtoa.sel(wl=slice(lo, hi)), rep.Rtoa.sel(wl=slice(lo, hi)), rtol=1e-10)
        np.testing.assert_allclose(lbl.Ed.sel(wl=slice(lo, hi)), rep.Ed.sel(wl=slice(lo, hi)), rtol=1e-10)
    for lo, hi in [(686, 696), (759, 770)]:
        assert float(lbl.Ed.sel(wl=slice(lo, hi)).mean()) > float(rep.Ed.sel(wl=slice(lo, hi)).mean())
        assert float(lbl.Rtoa.sel(wl=slice(lo, hi)).mean()) > float(rep.Rtoa.sel(wl=slice(lo, hi)).mean())
    assert np.isfinite(lbl.Rtoa).all()


@pytest.mark.parametrize('o2_model', ['reptran', 'lbl'])
@pytest.mark.parametrize('coupling', ['effective_air_mass', 'path_length'])
def test_gas_coupling(clear_water, o2_model, coupling):
    """Effective air masses: same signal outside the absorption windows; brighter TOA reflectance (path
    reflectance less absorbed) and lower irradiance (longer skylight paths) in the bands."""
    kwargs = dict(vza=angles('vza', [0., 10.]), azi=angles('azi', [90.]), o2_model=o2_model)
    dec = Process(gas_coupling='decoupled', **kwargs)
    dec.execute()
    assert dec.gas_coupling == 'decoupled'
    assert dec.Tg_atm is dec.Tg_du and dec.Tg_Ed is dec.Tg_d
    process = Process(gas_coupling=coupling, **kwargs)
    assert process.coupling is not None
    process.execute()
    eff, ref = process.radcalnet_db, dec.radcalnet_db
    assert np.isfinite(eff.Rtoa).all()
    # 698-712 nm: window of the path-length table only (gasabs >= 0.5)
    uncoupled, windows = [(400, 680), (740, 755), (840, 885), (1000, 1100)], [(686, 696), (759, 770), (815, 830), (930, 950)]
    (windows if coupling == 'path_length' else uncoupled).append((700, 710))
    for lo, hi in uncoupled:
        for name in ('Rtoa', 'Ratm', 'Ed'):
            np.testing.assert_allclose(eff[name].sel(wl=slice(lo, hi)), ref[name].sel(wl=slice(lo, hi)),
                                       rtol=1e-10)
    for lo, hi in windows:
        band = slice(lo, hi)
        assert float(eff.Ratm.sel(wl=band).mean()) > float(ref.Ratm.sel(wl=band).mean())
        assert float(eff.Rtoa.sel(wl=band).mean()) > float(ref.Rtoa.sel(wl=band).mean())
        assert float(eff.Ed.sel(wl=band).mean()) < float(ref.Ed.sel(wl=band).mean())
    with pytest.raises(ValueError):
        Process(gas_coupling='coupled')


def test_default_gas_coupling(clear_water):
    """The photon path-length model is the default coupling of the gaseous absorption with the scattering."""
    assert clear_water.gas_coupling == 'path_length'
    assert set(clear_water.coupling.table.form) == {'ppld'}


def test_turbid_water_brighter_in_red():
    """More water-leaving signal in the red for the turbid template than for the clear-water one."""
    rtoa = {}
    for name, template in [('clear', CLEAR_WATER), ('turbid', TURBID_WATER)]:
        process = Process(input_db=xr.open_dataset(template))
        process.execute()
        rtoa[name] = process.radcalnet_db.Rtoa.sel(wl=slice(640, 680)).mean('wl')
    assert (rtoa['turbid'] > rtoa['clear']).all()


def test_single_measurement():
    """A single measurement (time of length 1) gives the same spectrum as within a series."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=[0, 1])
    kwargs = dict(vza=angles('vza', [10.]), azi=angles('azi', [90.]))
    series = Process(input_db=input_db, **kwargs)
    series.execute()
    single = Process(input_db=input_db.isel(time=[0]), **kwargs)
    single.execute()
    np.testing.assert_allclose(single.radcalnet_db.Rtoa, series.radcalnet_db.Rtoa.isel(time=0), rtol=1e-6)


def test_aerosol_combination_argument():
    process = Process()
    process.execute(aerosol_combination=[0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(process.radcalnet_db.aerosol_combination.values, [0, 0, 0, 1, 0, 0])
    # on an executed process, whatever the type: the new mixture is used
    maritime = process.radcalnet_db.Rtoa.copy()
    process.execute(aerosol_combination=(0, 0, 1, 0, 0, 0))
    assert float(np.abs(process.radcalnet_db.Rtoa / maritime - 1).sel(wl=865, method='nearest').max()) > 0.01
    with pytest.raises(ValueError, match='sum to 1'):
        process.execute(aerosol_combination=[0, 0.5, 0, 0, 0, 0])


def test_missing_inputs(caplog):
    """A measurement without Rrs or AOT gives NaN, not a partial signal, and leaves the others unchanged."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 4)).load()
    reference = Process(input_db=input_db)
    reference.execute()
    db = input_db.copy(deep=True)
    db['Rrs'][{'time': 1}] = np.nan
    db['aot550'][{'time': 2}] = np.nan
    for extension in ('pure_water', 'zero'):
        process = Process(input_db=db, rrs_extension=extension)
        with caplog.at_level('WARNING'):
            process.execute()
        out = process.radcalnet_db
        assert out.Rtoa.isel(time=[1, 2]).isnull().all() and out.Rtoa.isel(time=[0, 3]).notnull().all()
        assert out.Ed.isel(time=2).isnull().all() and out.Ed.isel(time=[0, 1, 3]).notnull().all()
        assert '1 of 4 measurement(s) without any Rrs value' in caplog.text and 'without AOT(550)' in caplog.text
        if extension == 'pure_water':
            xr.testing.assert_equal(out.Rtoa.isel(time=[0, 3]), reference.radcalnet_db.Rtoa.isel(time=[0, 3]))


def test_aot_above_reference_nodes(caplog):
    """AOT between 0.8 and the maximum of the tables is simulated, without changing the other measurements."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 3)).load()
    reference = Process(input_db=input_db)
    reference.execute()
    db = input_db.copy(deep=True)
    top = float(reference.lut.aero_lut.aot_ref.max())
    db['aot550'][{'time': 1}] = 0.95 * top
    db['aot550'][{'time': 2}] = top + 0.1
    process = Process(input_db=db)
    with caplog.at_level('WARNING'):
        process.execute()
    R = process.radcalnet_db.Rtoa
    assert R.isel(time=1).notnull().all() and R.isel(time=2).isnull().all()
    assert float(R.isel(time=1).sel(wl=865, method='nearest')) > float(R.isel(time=0).sel(wl=865, method='nearest'))
    xr.testing.assert_equal(R.isel(time=0), reference.radcalnet_db.Rtoa.isel(time=0))
    assert f'above {top:g}' in caplog.text


def test_geometry_out_of_range(caplog):
    """Azimuths are folded in 0-360 deg (coordinates of the caller kept); a warning for a too large viewing angle."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2))
    R = {}
    for azi in ([-90., 0.], [90., 0.]):
        process = Process(input_db=input_db, vza=angles('vza', [10., 80.]), azi=angles('azi', azi))
        with caplog.at_level('WARNING'):
            process.execute(sunglint='cm_iso_mix')
        R[azi[0]] = process.radcalnet_db
    assert list(R[-90.].azi) == [-90., 0.] and R[-90.].Rtoa.sel(vza=10.).notnull().all()
    for name in ('Rtoa', 'Rglint'):
        np.testing.assert_allclose(R[-90.][name], R[90.][name], rtol=1e-6)
    assert 'viewing zenith angle' in caplog.text


def test_downwelling_irradiance_alone():
    """lut_preparation then get_downwelling_irradiance give the Ed of execute, one spectrum per measurement."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 3))
    process = Process(input_db=input_db)
    process.lut_preparation()
    process.get_downwelling_irradiance()
    reference = Process(input_db=input_db)
    reference.execute()
    assert set(process.Ed.dims) == {'time', 'wl'}
    np.testing.assert_allclose(process.Ed.transpose('time', 'wl'), reference.radcalnet_db.Ed, rtol=1e-6, atol=1e-12)


def test_aerosol_combination_varying_with_time():
    """A combination per time (e.g. retrieved with kernel.Aerosol) gives, at each time, the same result as
    the combination of this time used for the whole series."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=[0, 1, 2])
    combs = [[0, 1., 0, 0, 0, 0], [0, 0, 0.5, 0.5, 0, 0], [0, 1., 0, 0, 0, 0]]   # (no WASO in the light LUT)
    comb = xr.DataArray(combs, coords={'time': input_db.time, 'model': radcalnet_oc.lut.AEROSOL_MODELS})
    kwargs = dict(input_db=input_db, vza=angles('vza', [0., 10.]), azi=angles('azi', [90.]))
    process = Process(**kwargs)
    process.execute(aerosol_combination=comb)
    rtoa = process.radcalnet_db.Rtoa
    for it in [0, 1]:
        constant = Process(**kwargs)
        constant.execute(aerosol_combination=combs[it])
        expected = constant.radcalnet_db.Rtoa.isel(time=it)
        np.testing.assert_allclose(rtoa.isel(time=it).transpose(*expected.dims), expected, rtol=1e-4)


# ------------------------------------
# command line
# ------------------------------------
def test_command_line(tmp_path):
    output = tmp_path / 'out.nc'
    status = run.main([str(CLEAR_WATER), '-o', str(output), '--vza', '0,10', '--azi', '90',
                       '--bands', '443,560,865', '--fwhm', '20'])
    assert status == 0
    with xr.open_dataset(output) as ds:
        assert dict(ds.Rtoa_bands.sizes) == {'time': 50, 'vza': 2, 'wl_band': 3}
        assert np.isfinite(ds.Rtoa_bands).all() and (ds.Rtoa_bands > 0).all()
        np.testing.assert_array_equal(ds.fwhm, [20, 20, 20])
        assert ds.attrs['source'].startswith(f'radcalnet_oc {radcalnet_oc.__version__}')
        assert ds.attrs['gas_coupling'] == 'path_length' and ds.attrs['o2_model'] == 'lbl'


def test_command_line_o2_model(tmp_path):
    output = tmp_path / 'out_lbl.nc'
    assert run.main([str(CLEAR_WATER), '-o', str(output), '--o2_model', 'lbl']) == 0
    with xr.open_dataset(output) as ds:
        assert np.isfinite(ds.Rtoa.sel(wl=slice(686, 696))).all()


def test_command_line_gas_coupling(tmp_path):
    output = tmp_path / 'out_eta.nc'
    assert run.main([str(CLEAR_WATER), '-o', str(output), '--gas_coupling', 'effective_air_mass']) == 0
    with xr.open_dataset(output) as ds:
        assert np.isfinite(ds.Rtoa.sel(wl=slice(890, 990))).all()


def test_command_line_no_clobber(tmp_path):
    output = tmp_path / 'out.nc'
    output.write_text('existing')
    assert run.main([str(CLEAR_WATER), '-o', str(output), '--no_clobber']) == 0
    assert output.read_text() == 'existing'


@pytest.mark.parametrize('args', [['--aerosol_combination', '0.5,0.5'],
                                  ['--bands', '443,560', '--fwhm', '10,20,30'],
                                  ['--o2_model', 'hitran'],
                                  ['--gas_coupling', 'coupled']])
def test_command_line_errors(tmp_path, args):
    output = tmp_path / 'bad.nc'
    assert run.main([str(CLEAR_WATER), '-o', str(output), *args]) == 1
    assert not output.exists()


def test_command_line_version(capsys):
    with pytest.raises(SystemExit):
        run.main(['--version'])
    assert radcalnet_oc.__version__ in capsys.readouterr().out


@pytest.fixture(scope='module')
def glint_run():
    """Process with the direct sunglint on 4 measurements, from near-specular to far geometries."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 4))
    process = Process(input_db=input_db, vza=angles('vza', [5., 30.]), azi=angles('azi', [0., 60., 180.]))
    process.execute(sunglint='cm_iso_mix')
    return process


def test_sunglint_output(glint_run):
    """compute_sunglint adds the glint variables without changing Rtoa; Rtoa_glint = Rtoa + Rglint."""
    db = glint_run.radcalnet_db
    for name in ['Rglint', 'Rg_surface', 'Rtoa_glint', 'glint_angle', 'glint_fraction', 'glint_flags']:
        assert name in db, name
    assert db.glint_flags.dtype == np.uint8
    assert db.glint_flags.attrs['flag_meanings'].split() == list(radcalnet_oc.GLINT_FLAGS)
    np.testing.assert_allclose(db.Rtoa_glint, db.Rtoa + db.Rglint)
    assert (db.Rglint >= 0).all()


def test_sunglint_toa_formula(glint_run):
    """Rglint = Tg_du exp(-(tau_r + tau_a) (1/mu0 + 1/muv)) Rg_surface, with the gaseous transmittance of the whole
    Sun-surface-sensor path (not the product of the one-way ones, different in the line-by-line O2 bands)."""
    p = glint_run
    db = p.radcalnet_db
    t, v, a = 0, 1, 0
    sza, vza = float(p.sza[t]), float(p.vza[v])
    Rg = radcalnet_oc.Sunglint(sza, vza, 180. - float(p.azi[a])).sunglint(float(p.wind[t]), stats='cm_iso_mix')[0]
    tau_r, tau_a = p.optical_thickness()
    tau = (tau_r + tau_a).isel(time=t)
    Tdir = np.exp(-tau * (1 / np.cos(np.radians(sza)) + 1 / np.cos(np.radians(vza))))
    two_way = p.Tg_du.isel(time=t).sel(vza=vza)
    got = db.Rglint.isel(time=t, vza=v, azi=a)
    np.testing.assert_allclose(got, two_way * Tdir * Rg, rtol=1e-3, atol=1e-12)
    # the product of the one-way transmittances is different in the O2-A band, and equal at 1610 nm
    ratio = (p.Tg_d * p.Tg_u).isel(time=t).sel(vza=vza) / two_way
    assert float(np.abs(ratio.sel(wl=slice(759, 770)) - 1).max()) > 0.05
    assert float(ratio.sel(wl=1610., method='nearest')) == pytest.approx(1, abs=1e-6)


def test_sunglint_flags(glint_run):
    """Glint flags: cumulative levels of the glint fraction at 865 nm and near-specular geometry."""
    db = glint_run.radcalnet_db
    F = radcalnet_oc.GLINT_FLAGS
    flags, frac, ang = db.glint_flags.values, db.glint_fraction.values, db.glint_angle.values
    np.testing.assert_array_equal((flags & F['glint_low']) > 0, frac >= 0.01)
    np.testing.assert_array_equal((flags & F['glint_moderate']) > 0, frac >= 0.1)
    np.testing.assert_array_equal((flags & F['glint_high']) > 0, frac >= 0.5)
    np.testing.assert_array_equal((flags & F['glint_near_specular']) > 0, ang < 30.)
    # the levels are nested, and far from the specular direction the glint is at most low (heavy tail)
    assert np.all((flags & F['glint_high'] == 0) | (flags & F['glint_moderate'] > 0))
    assert np.all((flags & F['glint_moderate'])[ang > 50.] == 0)
    # near the specular direction (vza 30, azi 0, sza ~ 30-60) the glint dominates
    assert (db.glint_flags.sel(vza=30., azi=0.) & F['glint_moderate'] > 0).any()


def test_sunglint_uncertainty(glint_run):
    """Glint uncertainty: spectral Rglint_unc >= 0, spectral flag glint_uncertain where Rglint_unc / Rtoa_glint
    > 5 %, glint_unc_rel its largest value in the windows; near the specular direction the glint is uncertain."""
    db = glint_run.radcalnet_db
    for name in ['Rglint_unc', 'glint_uncertain', 'glint_unc_rel', 'glint_unc_wl']:
        assert name in db, name
    assert (db.Rglint_unc >= 0).all()
    assert db.glint_uncertain.dtype == np.uint8 and 'wl' in db.glint_uncertain.dims
    np.testing.assert_array_equal(db.glint_uncertain.values, (db.Rglint_unc / db.Rtoa_glint).values > 0.05)
    assert db.glint_uncertain.attrs['flag_meanings'] == 'glint_ok glint_uncertain'
    assert (db.glint_uncertain.sel(vza=30., azi=0.).sel(wl=865., method='nearest') == 1).all()
    # the uncertain fraction of the bands grows from the blue to the SWIR (decreasing TOA signal)
    frac = db.glint_uncertain.mean(['time', 'vza', 'azi'])
    assert float(frac.sel(wl=2190., method='nearest')) >= float(frac.sel(wl=443., method='nearest'))
    # the windows exclude the saturated absorption bands
    assert not np.isin(np.round(db.glint_unc_wl.values), np.arange(1355, 1415)).any()


def test_uncertainty_budget(glint_run):
    """Uncertainty budget: one term per input (central differences through Process) and the glint term, combined
    in quadrature; a zero input uncertainty gives a zero term; the nominal simulation and the LUT are unchanged."""
    from radcalnet_oc.uncertainty import uncertainty_budget
    p = glint_run
    R0 = p.radcalnet_db.Rtoa.copy()
    ratm_lut = p.lut.Rdiff_lut.copy()
    db = uncertainty_budget(p, inputs={'aot550': ('abs', 0.02), 'tco3': ('rel', 0.)})
    for name in ['u_aot550', 'u_tco3', 'u_glint', 'u_model', 'u_total', 'u_total_rel']:
        assert name in db, name
    assert float(db.u_tco3.max()) == 0.
    assert float(db.u_aot550.sel(wl=865., method='nearest').min()) > 0.
    np.testing.assert_allclose(db.u_total, np.sqrt(db.u_aot550 ** 2 + db.u_tco3 ** 2 + db.u_glint ** 2
                                                   + db.u_model.transpose(*db.u_total.dims) ** 2))
    np.testing.assert_allclose(db.u_total_rel, db.u_total / db.Rtoa_glint)
    xr.testing.assert_identical(db.Rtoa, R0)
    xr.testing.assert_identical(p.lut.Rdiff_lut, ratm_lut)
    # the AOT term grows with the path reflectance from the blue to the near infrared (relative to Rtoa)
    rel = (db.u_aot550 / db.Rtoa).isel(time=0, vza=0, azi=1)
    assert float(rel.sel(wl=865., method='nearest')) > float(rel.sel(wl=443., method='nearest'))


def test_rayleigh_pressure():
    """Pressure scaling of the Rayleigh scattering: nil at the pressure of the LUT, Ratm larger at higher pressure,
    by less than the Rayleigh optical thickness ratio, and mostly in the blue; diffuse transmittances reduced."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2))
    geom = dict(vza=angles('vza', [10.]), azi=angles('azi', [90.]))
    runs = {}
    for P in [1015.2, 1035.5]:
        db = input_db.copy()
        db['pressure'] = db.pressure * 0 + P
        for flag in [False, True]:
            p = Process(input_db=db, rayleigh_pressure=flag, **geom)
            p.execute()
            runs[(P, flag)] = p
    xr.testing.assert_allclose(runs[(1015.2, True)].radcalnet_db.Rtoa, runs[(1015.2, False)].radcalnet_db.Rtoa)
    hi, ref = runs[(1035.5, True)].radcalnet_db, runs[(1035.5, False)].radcalnet_db
    rel = ((hi.Ratm - ref.Ratm) / ref.Ratm).isel(time=0)
    r443, r2190 = float(rel.sel(wl=443., method='nearest')), float(rel.sel(wl=2190., method='nearest'))
    assert 0.01 < r443 < 0.02 and 0 < r2190 < r443
    assert hi.attrs['rayleigh_pressure'] == 1 and ref.attrs['rayleigh_pressure'] == 0
    p = runs[(1035.5, True)]
    assert float(p.Tra_d.isel(time=0).sel(wl=443., method='nearest')) < \
        float(runs[(1035.5, False)].Tra_d.isel(time=0).sel(wl=443., method='nearest'))


def test_sunglint_single_geometry():
    """Nadir view with one azimuth (the azimuth is squeezed out of Rtoa): the glint has the dimensions of Rtoa."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 3))
    process = Process(input_db=input_db, vza=angles('vza', [0.]), azi=angles('azi', [0.]))
    process.execute(sunglint='cm_iso_mix')
    db = process.radcalnet_db
    assert db.Rglint.dims == db.Rtoa.dims
    assert db.glint_flags.dims == ('time',)
    np.testing.assert_allclose(db.Rtoa_glint, db.Rtoa + db.Rglint)
    np.testing.assert_allclose(db.glint_angle, input_db.sza, atol=1e-6)


@pytest.fixture(scope='module')
def boa_run():
    """Process run on the clear-water template (nadir view), with the direct and diffuse BOA irradiance."""
    process = Process(vza=angles('vza', [0.]), azi=angles('azi', [90.]))
    process.execute()
    process.boa_irradiance()
    return process


def test_boa_irradiance_closure(boa_run):
    """Edir + Ediff = Ed of the simulation, both non-negative, added to radcalnet_db."""
    db = boa_run.radcalnet_db
    for name in ['Edir', 'Ediff', 'Tdir', 'tau_r', 'tau_a']:
        assert name in db, name
    np.testing.assert_allclose(db.Edir + db.Ediff, db.Ed, rtol=1e-10)
    assert float(db.Edir.min()) >= 0 and float(db.Ediff.min()) >= 0
    assert db.Edir.attrs['unit'] == 'mW m-2 nm-1'
    assert (db.Tdir <= boa_run.Tra_d.squeeze() + 1e-6).all()


def test_boa_irradiance_direct_beam(boa_run):
    """Outside the gaseous bands, Edir = E0 Tg exp(-(tau_r + tau_a) / mu0); the direct fraction grows with the
    wavelength (Rayleigh and aerosol scattering decrease)."""
    db = boa_run.radcalnet_db.isel(time=0)
    p = boa_run
    wl = 550.
    tau = float((db.tau_r + db.tau_a).sel(wl=wl, method='nearest'))
    mu0 = float(p.mu0.isel(time=0))
    expected = float((p.E0 * p.Tg_d).isel(time=0).sel(wl=wl, method='nearest')) * np.exp(-tau / mu0)
    assert float(db.Edir.sel(wl=wl, method='nearest')) == pytest.approx(expected, rel=1e-10)
    f = (db.Edir / db.Ed)
    f443, f865, f1610 = (float(f.sel(wl=w, method='nearest')) for w in (443., 865., 1610.))
    assert 0.4 < f443 < f865 < f1610 < 1.


def test_boa_irradiance_decoupled_not_limited():
    """With the decoupled gaseous transmittance (same Tg for the direct beam and Ed), Edir never exceeds Ed."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 3))
    process = Process(input_db=input_db, vza=angles('vza', [0.]), azi=angles('azi', [90.]),
                      gas_coupling='decoupled')
    process.execute()
    out = process.boa_irradiance()
    assert out.Edir.attrs['n_limited'] == 0


def test_boa_irradiance_needs_execute():
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2))
    with pytest.raises(RuntimeError, match='execute'):
        Process(input_db=input_db, vza=angles('vza', [0.]), azi=angles('azi', [90.])).boa_irradiance()


def test_uncertainty_budget_inputs():
    """Name of Rrs of the process, perturbations limited by a bound scaled to the full uncertainty, empty budget."""
    from radcalnet_oc.uncertainty import uncertainty_budget
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2)).load()
    input_db['Rrs_3'] = 3 * input_db.Rrs
    input_db['aot550'][:] = [0.002, 0.012]
    at = dict(wl=865., method='nearest')
    process = Process(input_db=input_db, Rrs_name='Rrs_3')
    process.execute()
    db = uncertainty_budget(process, inputs={'Rrs': ('rel', 0.05), 'aot550': ('abs', 0.01)})
    water = (process.Rtoa - process.Ratm).sel(wl=560., method='nearest').squeeze()
    np.testing.assert_allclose(db.u_Rrs.sel(wl=560., method='nearest'), 0.05 * water, rtol=1e-3)
    u = db.u_aot550.sel(**at).values
    assert u[0] == pytest.approx(u[1], rel=0.1)       # 0-0.012 and 0.002-0.022: about the same sensitivity
    with pytest.raises(ValueError, match='without any term'):
        uncertainty_budget(process, inputs={})


def test_model_uncertainty(glint_run):
    """Model gap per sunglint level and sun zenith angle: defined everywhere, larger for the near-specular and high
    glint than without glint at 865 nm, interpolated between the bands of the table and constant beyond."""
    from radcalnet_oc.uncertainty import model_uncertainty, glint_level, MODEL_UNC_FILE
    import pandas as pd
    np.testing.assert_array_equal(glint_level([0, 1, 3, 7, 9, 15]),
                                  ['none', 'low', 'moderate', 'high', 'near_specular', 'near_specular'])
    db = glint_run.radcalnet_db
    u = model_uncertainty(db)
    assert set(u.dims) == set(db.glint_flags.dims) | {'wl'}
    assert np.isfinite(u).all() and float(u.min()) > 0
    t = pd.read_csv(MODEL_UNC_FILE, comment='#')
    at865 = t[t.wl == 865].groupby('level').u_model.median()
    assert at865['near_specular'] > at865['none'] and at865['high'] > at865['low']
    # constant beyond the bands of the table, between them in the range of the neighbours
    flags = db.glint_flags.isel(time=0, vza=0, azi=0)
    spec = u.isel(time=0, vza=0, azi=0)
    assert float(spec.sel(wl=400., method='nearest')) == pytest.approx(float(spec.sel(wl=443., method='nearest')), rel=0.05)
    lo, hi = sorted([float(spec.sel(wl=w, method='nearest')) for w in (665., 865.)])
    assert lo - 1e-9 <= float(spec.sel(wl=760., method='nearest')) <= hi + 1e-9
    # value of the table for the level and the sun zenith angle of the measurement
    row = t[(t.wl == 865) & (t.level == str(glint_level(flags))) & (t.sza_min <= float(flags.sza)) & (t.sza_max > float(flags.sza))]
    assert float(spec.sel(wl=865., method='nearest')) == pytest.approx(float(row.u_model.iloc[0]), rel=0.02)


@pytest.fixture(scope='module')
def whitecap_run():
    """Process with the whitecaps on 4 measurements, winds from 2 to 15 m/s."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 4))
    input_db['wind'] = ('time', [2., 6., 10., 15.])
    process = Process(input_db=input_db, vza=angles('vza', [5., 30.]), azi=angles('azi', [0., 90.]))
    process.execute(sunglint='cm_iso_mix', whitecaps='dierssen2019')
    return process


def test_whitecaps_output(whitecap_run):
    """compute_whitecaps adds the whitecap variables, positive and growing with the wind, without changing Rtoa
    nor Rtoa_glint."""
    from coxmunk import whitecap_coverage
    db = whitecap_run.radcalnet_db
    for name in ['whitecap_coverage', 'Rwc_surface', 'Rwhitecaps', 'Rwhitecaps_unc']:
        assert name in db, name
    assert db.Rwhitecaps.dims == db.Rtoa.dims
    np.testing.assert_allclose(db.whitecap_coverage, whitecap_coverage(np.array([2., 6., 10., 15.])))
    # positive in the atmospheric windows (nil in the saturated gas bands) and growing with the wind
    assert (db.Rwhitecaps >= 0).all()
    win = db.Rwhitecaps.sel(wl=[443., 560., 665., 865., 1610., 2190.], method='nearest')
    assert (win > 0).all()
    assert (win.diff('time') > 0).all()
    np.testing.assert_allclose(db.Rtoa_glint, db.Rtoa + db.Rglint)
    np.testing.assert_allclose(db.Rwhitecaps_unc, db.Rwhitecaps)


def test_whitecaps_toa_formula(whitecap_run):
    """Rwhitecaps = Tg_w tra_u Tra_d f(U) 0.22 a_wc(wl): Lambertian surface term attenuated as the water-leaving
    term; the transmittances are below 1 and lowest in the blue."""
    from coxmunk.foam import foam_reflectance
    p = whitecap_run
    db = p.radcalnet_db
    t, v, a = 3, 1, 0
    for wl in (560., 865., 1610., 2190.):
        w = float(p.full_wl.sel(wl=wl, method='nearest'))
        T = float((p.tra_u * p.Tg_w * p.Tra_d).isel(time=t).sel(vza=float(p.vza[v])).sel(wl=w))
        expected = T * float(db.whitecap_coverage[t]) * float(foam_reflectance(w))
        got = float(db.Rwhitecaps.isel(time=t, vza=v, azi=a).sel(wl=w))
        assert got == pytest.approx(expected, rel=1e-6)
    ratio = (db.Rwhitecaps / db.Rwc_surface).isel(time=t, vza=v, azi=a)
    assert float(ratio.max()) < 1.
    assert float(ratio.sel(wl=443., method='nearest')) < float(ratio.sel(wl=865., method='nearest'))
    # at 15 m/s, the foam is about 0.04 x 0.22 = 1e-2 at the surface in the visible, 6e-4 at 2190 nm
    assert float(db.Rwc_surface.isel(time=t).sel(wl=550., method='nearest')) == pytest.approx(9e-3, rel=0.05)
    assert float(db.Rwc_surface.isel(time=t).sel(wl=2190., method='nearest')) == pytest.approx(5.8e-4, rel=0.1)


def test_whitecaps_models_and_errors():
    """frouin1996: same visible term, NaN above 1650 nm; unknown model refused; compute_whitecaps needs execute."""
    input_db = xr.open_dataset(CLEAR_WATER).isel(time=slice(0, 2))
    p = Process(input_db=input_db, vza=angles('vza', [10.]), azi=angles('azi', [90.]))
    with pytest.raises(AttributeError):
        p.compute_whitecaps()
    p.execute(whitecaps='frouin1996', whitecaps_kw={'coverage_unc': 0.5})
    db = p.radcalnet_db
    assert 'Rglint' not in db
    assert db.Rwhitecaps.sel(wl=slice(None, 1600.)).notnull().all()
    assert db.Rwhitecaps.sel(wl=slice(1700., None)).isnull().all()
    np.testing.assert_allclose(db.Rwhitecaps_unc, 0.5 * db.Rwhitecaps)
    vis = db.Rwhitecaps.sel(wl=550., method='nearest')
    p.compute_whitecaps('dierssen2019')
    np.testing.assert_allclose(p.radcalnet_db.Rwhitecaps.sel(wl=550., method='nearest'), vis, rtol=1e-4)
    with pytest.raises(ValueError, match='unknown foam model'):
        p.compute_whitecaps('koepke')


def test_uncertainty_budget_whitecaps(whitecap_run):
    """The whitecap term enters the uncertainty budget in quadrature (and can be left out)."""
    import copy
    from radcalnet_oc.uncertainty import uncertainty_budget
    p = copy.copy(whitecap_run)
    p.radcalnet_db = whitecap_run.radcalnet_db.copy()
    db = uncertainty_budget(p, inputs={}, model=False)
    np.testing.assert_allclose(db.u_whitecaps, db.Rwhitecaps_unc)
    np.testing.assert_allclose(db.u_total, np.sqrt(db.u_glint ** 2 + db.u_whitecaps ** 2))
    p.radcalnet_db = whitecap_run.radcalnet_db.copy()
    db = uncertainty_budget(p, inputs={}, model=False, whitecaps=False)
    assert 'u_whitecaps' not in db
