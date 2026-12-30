"""Look-up tables, spectral functions, auxiliary data and spectral responses."""

import numpy as np
import pytest
import xarray as xr

from radcalnet_oc import lut as lut_module
from radcalnet_oc.config import LUT_FILE_BACKUP
from radcalnet_oc.lut import (LUT, AuxData, SolarIrradiance, Spectral, Gamma2sigma, gaussian,
                              super_gaussian, super_gaussian_fwhm2sigma, wind_weights)

from conftest import FULL_LUT, requires_full_lut


@pytest.fixture(scope='module')
def light_lut():
    """LUT object with the light TOA LUT of the package."""
    return LUT(lut_file=LUT_FILE_BACKUP)


# ------------------------------------
# spectral functions
# ------------------------------------
def test_gamma2sigma():
    assert Gamma2sigma(2 * np.sqrt(2 * np.log(2))) == pytest.approx(1)


def test_gaussian_normalized():
    x = np.arange(400, 700, 0.1)
    g = gaussian(x, 550., 10.)
    assert np.trapezoid(g, x) == pytest.approx(1, rel=1e-4)
    assert x[np.argmax(g)] == pytest.approx(550)


@pytest.mark.parametrize('expon', [2., 3., 6.])
def test_super_gaussian_fwhm(expon):
    fwhm, mu = 20., 550.
    sigma = super_gaussian_fwhm2sigma(fwhm, expon)
    peak = super_gaussian(mu, mu=mu, sigma=sigma, expon=expon)
    assert super_gaussian(mu + fwhm / 2, mu=mu, sigma=sigma, expon=expon) / peak == pytest.approx(0.5)
    assert super_gaussian(mu - fwhm / 2, mu=mu, sigma=sigma, expon=expon) / peak == pytest.approx(0.5)


def test_super_gaussian_is_gaussian_for_expon_2():
    x = np.linspace(500, 600, 11)
    np.testing.assert_allclose(super_gaussian(x, mu=550., sigma=10., expon=2.), gaussian(x, 550., 10.),
                               rtol=1e-5)


# ------------------------------------
# auxiliary data
# ------------------------------------
def test_rayleigh_optical_thickness():
    rot = AuxData().rot
    assert float(rot.interp(wl=550)) == pytest.approx(0.0973, rel=0.02)   # Bodhaine et al. (1999)
    assert (rot.sel(wl=slice(350, 2500)).diff('wl') < 0).all()            # decreases with wavelength


def test_auxdata_interpolation():
    wl = np.arange(400, 900, 10)
    aux = AuxData(wl=wl)
    np.testing.assert_array_equal(aux.rot.wl, wl)
    np.testing.assert_array_equal(aux.sunglint_eps.wl, wl)
    assert np.isfinite(aux.rot).all()


def test_solar_irradiance():
    solar = SolarIrradiance()
    for name in ['tsis', 'thuillier', 'thuillier2003', 'gueymard', 'kurucz']:
        f0 = getattr(solar, name)
        # extraterrestrial irradiance in mW m-2 nm-1: about 1850 at 550 nm, 960 at 865 nm
        assert float(f0.sel(wl=slice(545, 555)).mean()) == pytest.approx(1870, rel=0.05), name
        assert float(f0.sel(wl=slice(860, 870)).mean()) == pytest.approx(960, rel=0.05), name


def test_thuillier_2003_and_atlas3():
    '''The ATLAS3 file is 1.4 % above the Thuillier (2003) composite from 500 to 2400 nm.'''
    solar = SolarIrradiance()
    t03 = solar.thuillier2003
    assert t03.attrs['units'] == 'mW/m2/nm' and np.isfinite(t03).all()
    assert 300 <= float(t03.wl.min()) < 301 and float(t03.wl.max()) == pytest.approx(2397.5, abs=0.1)
    for lo, hi in [(500, 700), (1000, 1300), (1500, 1700), (2000, 2300)]:
        sel = t03.sel(wl=slice(lo, hi))
        ratio = solar.thuillier.interp(wl=sel.wl) / sel
        assert float(ratio.mean()) == pytest.approx(1.014, abs=0.001), (lo, hi)


def test_thuillier_2003_sentinel2_e0():
    '''Sentinel-2A L1C solar irradiances of the SWIR bands (Thuillier 2003 over the MSI responses), within 0.5 %
    with Gaussian responses of the band centre and width.'''
    solar = SolarIrradiance()
    spectral = Spectral(central_wl=np.array([1613.7, 2202.4]), fwhm=np.array([94.2, 184.6]))
    e0 = spectral.convolve2(solar.thuillier2003.rename('F0')).values
    np.testing.assert_allclose(e0, [245.59, 85.25], rtol=0.005)


# ------------------------------------
# spectral responses
# ------------------------------------
def test_convolution_of_constant_and_linear_signals():
    wl = np.arange(350, 1000, 0.5)
    spectral = Spectral(central_wl=np.array([443., 560., 865.]), fwhm=20.)
    constant = xr.DataArray(np.full(wl.size, 0.3), coords={'wl': wl}, dims='wl', name='R')
    np.testing.assert_allclose(spectral.convolve2(constant).values, 0.3, rtol=1e-6)
    # symmetric responses: the band value of a linear signal is its value at the central wavelength
    linear = xr.DataArray(1e-3 * wl, coords={'wl': wl}, dims='wl', name='R')
    np.testing.assert_allclose(spectral.convolve2(linear).values, 1e-3 * spectral.central_wl, rtol=1e-4)


def test_convolution_multidimensional():
    wl = np.arange(350, 1000, 1.)
    signal = xr.DataArray(np.ones((4, wl.size)), coords={'time': range(4), 'wl': wl},
                          dims=('time', 'wl'), name='Rtoa')
    spectral = Spectral(central_wl=np.array([490., 665.]), fwhm=np.array([10., 30.]))
    bands = spectral.convolve2(signal)
    assert isinstance(bands, xr.Dataset)
    assert dict(bands.Rtoa.sizes) == {'time': 4, 'wl': 2}
    np.testing.assert_allclose(bands.Rtoa.values, 1, rtol=1e-6)


def _trapezoid_convolution(wl, signal, rsr):
    """Reference band value of Eq. (convolution), trapezoidal rule on the signal wavelengths."""
    return np.trapezoid(signal * rsr, wl) / np.trapezoid(rsr, wl)


@pytest.mark.parametrize('expon', [None, 2., 3., 4.5])
def test_convolution_matches_trapezoid(expon):
    """The weight matrix gives the trapezoidal-rule convolution with the modelled responses."""
    wl = np.arange(350, 1100, 0.7)
    signal = 0.1 + 0.05 * np.sin(wl / 30.) - 0.04 * np.exp(-((wl - 761) / 1.5) ** 2)
    spectral = Spectral(central_wl=np.array([443., 761., 865.]), fwhm=np.array([10., 5., 40.]))
    da = xr.DataArray(signal, coords={'wl': wl}, dims='wl', name='R')
    if expon is None:
        bands = spectral.convolve(da).values
        sigmas = [Gamma2sigma(f) for f in spectral.fwhm.values]
        refs = [_trapezoid_convolution(wl, signal, gaussian(wl, mu, s))
                for mu, s in zip(spectral.central_wl, sigmas)]
    else:
        bands = spectral.convolve2(da, expon=expon, threshold=0.).values
        refs = [_trapezoid_convolution(wl, signal, super_gaussian(
            wl, mu=mu, sigma=super_gaussian_fwhm2sigma(f, expon), expon=expon))
            for mu, f in zip(spectral.central_wl, spectral.fwhm.values)]
    np.testing.assert_allclose(bands, refs, rtol=1e-6)


def test_convolution_threshold_relative_to_peak():
    """The threshold is a fraction of the peak response: the window grows with the FWHM."""
    wl = np.arange(350, 2500, 0.5)
    for fwhm in [5., 50., 300.]:
        rsr = Spectral(central_wl=np.array([1600.]), fwhm=fwhm).responses(wl, expon=3, threshold=1e-4)[:, 0]
        kept = wl[rsr > 0]
        # half width at which exp(-z^3 / 2) = 1e-4
        sigma = super_gaussian_fwhm2sigma(fwhm, 3)
        expected = sigma * (2 * np.log(1e4)) ** (1 / 3)
        assert abs((kept.max() - kept.min()) / 2 - expected) <= 0.5


def test_convolution_reflectance_weighted_by_e0():
    """Band reflectance of a sensor: ratio of the band radiance to the band irradiance."""
    wl = np.arange(400., 520., 0.5)
    E0 = xr.DataArray(1000. + 5 * (wl - 400.), coords={'wl': wl}, dims='wl')
    R = xr.DataArray(np.stack([0.2 * (wl / 443.) ** -4, 0.1 * (wl / 443.) ** -1]), coords={'time': [0, 1], 'wl': wl},
                     dims=('time', 'wl'), name='R')
    spectral = Spectral(np.array([443., 490.]), 20.)
    expected = spectral.convolve2((R * E0).rename('R')).R / spectral.convolve2(E0)
    got = spectral.convolve2(R, E0=E0).R
    assert got.dims == R.dims
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    np.testing.assert_allclose(spectral.convolve2(R[0], E0=E0), expected[0], rtol=1e-6)
    # irradiance growing with the wavelength, reflectance decreasing: lower than the plain mean
    assert (got < spectral.convolve2(R).R).all()
    gauss = spectral.convolve(R, E0=E0).squeeze('variable')
    np.testing.assert_allclose(gauss, (spectral.convolve(R * E0) / spectral.convolve(E0)).squeeze('variable'), rtol=1e-6)
    # one irradiance per time
    np.testing.assert_allclose(spectral.convolve2(R, E0=E0 * xr.DataArray([1., 2.], dims='time')).R, got, rtol=1e-6)
    with pytest.raises(ValueError, match='wavelengths of the signal'):
        spectral.convolve2(R, E0=E0[1:])


@pytest.mark.parametrize('combination', [[0, .5, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0], [0, 1.5, 0, -.5, 0, 0],
                                         [0, np.nan, 0, 1, 0, 0], [0.5, 0.5], 1.])
def test_aerosol_combination_invalid(light_lut, combination):
    with pytest.raises(ValueError, match='aerosol_combination'):
        light_lut.lut_preparation(aerosol_combination=combination)


def test_aerosol_model_not_in_light_lut(light_lut):
    with pytest.raises(ValueError, match='WASO_rh0 not in the look-up table'):
        light_lut.lut_preparation(aerosol_combination=[0, 0, 0, 0.5, 0, 0.5])


def test_convolution_from_srf():
    """Tabulated responses (from_srf) give the same band values as the modelled responses they sample;
    centroid, FWHM and band names are taken from the table."""
    wl = np.arange(350, 1100, 0.5)
    signal = xr.DataArray(0.1 + 0.05 * np.sin(wl / 30.), coords={'wl': wl}, dims='wl', name='R')
    model = Spectral(central_wl=np.array([490., 865.]), fwhm=np.array([20., 40.]))
    wl_srf = np.arange(400, 1000., 0.5)
    values = model.responses(wl_srf, expon=3).T * 0.8
    values[0, wl_srf > 600] = np.nan        # band tabulated on a shorter range, padded with NaN
    srf = xr.DataArray(values[:, ::-1], coords={'band': ['B2', 'B8A'], 'wl': wl_srf[::-1]},
                       dims=('band', 'wl'))
    spectral = Spectral.from_srf(srf)
    np.testing.assert_allclose(spectral.central_wl, [490., 865.], atol=1e-6)
    np.testing.assert_allclose(spectral.fwhm.values, [20., 40.], rtol=1e-3)
    bands = spectral.convolve2(signal)
    np.testing.assert_array_equal(bands.band.values, ['B2', 'B8A'])
    np.testing.assert_allclose(bands.values, model.convolve2(signal, expon=3).values, rtol=1e-5)


def test_convolution_from_srf_asymmetric():
    """For an asymmetric response, the central wavelength is the response-weighted mean."""
    wl_srf = np.arange(500, 650., 0.1)
    response = np.where(wl_srf < 560, np.exp(-((wl_srf - 560) / 5) ** 2), np.exp(-((wl_srf - 560) / 15) ** 2))
    srf = xr.DataArray(response[None], coords={'wl': wl_srf}, dims=('band', 'wl'))
    spectral = Spectral.from_srf(srf)
    expected = 560 + (15 - 5) / np.sqrt(np.pi)          # mean of the two half-Gaussians
    np.testing.assert_allclose(spectral.central_wl, expected, atol=1e-3)
    np.testing.assert_allclose(spectral.fwhm.values, np.sqrt(np.log(2)) * (5 + 15), rtol=1e-3)
    assert spectral.band is None


def test_convolution_nan_only_in_bands_where_response_is_not_null():
    wl = np.arange(350, 1100, 1.)
    values = np.ones((3, wl.size))
    values[:, wl > 1090] = np.nan                       # far from the bands
    values[1, (wl > 860) & (wl < 870)] = np.nan         # within the 865 nm band, second spectrum only
    signal = xr.DataArray(values, coords={'time': range(3), 'wl': wl}, dims=('time', 'wl'), name='R')
    bands = Spectral(central_wl=np.array([490., 865.]), fwhm=20.).convolve2(signal).R.values
    np.testing.assert_array_equal(np.isnan(bands), [[False, False], [False, True], [False, False]])
    np.testing.assert_allclose(bands[~np.isnan(bands)], 1, rtol=1e-6)


def test_convolution_dask_and_cache():
    """A dask-backed signal is convolved lazily, with the same values; the weights are cached per grid."""
    wl = np.arange(350, 1100, 1.)
    rng = np.random.default_rng(0)
    signal = xr.DataArray(rng.random((6, wl.size)), coords={'time': range(6), 'wl': wl},
                          dims=('time', 'wl'), name='R')
    spectral = Spectral(central_wl=np.array([443., 560., 865.]), fwhm=20.)
    lazy = spectral.convolve2(signal.chunk({'time': 2})).R
    assert lazy.chunks is not None
    np.testing.assert_allclose(lazy.compute().values, spectral.convolve2(signal).R.values, rtol=1e-6)
    assert spectral.weights(wl, expon=3, threshold=1e-4) is spectral.weights(wl, expon=3, threshold=1e-4)
    # legacy list of band weights
    bands = spectral.band_weights(wl, expon=3, threshold=1e-4)
    np.testing.assert_allclose(spectral.convolve_nd(signal, bands).values,
                               spectral.convolve2(signal).R.values, rtol=1e-6)


def test_convolution_band_outside_signal():
    wl = np.arange(400, 900, 1.)
    signal = xr.DataArray(np.ones(wl.size), coords={'wl': wl}, dims='wl', name='R')
    bands = Spectral(central_wl=np.array([560., 2190.]), fwhm=20.).convolve2(signal).values
    np.testing.assert_allclose(bands[0], 1, rtol=1e-6)
    assert np.isnan(bands[1])


# ------------------------------------
# look-up tables
# ------------------------------------
def test_light_lut_used_without_full_lut():
    """Without the full TOA LUT (download switched off), the light LUT of the package is used."""
    assert LUT().lut_file == LUT_FILE_BACKUP
    assert LUT(lut_file='/no/such/lut.nc').lut_file == LUT_FILE_BACKUP


def test_lut_units(light_lut):
    assert float(light_lut.aero_lut.wl.min()) > 300            # nm
    assert float(light_lut.trans_lut.wl.min()) > 300
    assert set(light_lut.naot_lut.dims) == {'model', 'wl'}
    np.testing.assert_allclose(light_lut.naot_lut.interp(wl=550).values, 1, rtol=0.05)


@pytest.mark.parametrize('azi', [[0.], [20.], [45.], [360.], [0., 90.], [170., 180., 190.]])
def test_lut_preparation_azimuth(light_lut, azi):
    """Regression (a4dcb10): finite Rayleigh and path reflectances also when an azimuth is a node of the
    table, including 0 and 360 deg."""
    light_lut.lut_preparation(sza=[30., 50.], vza=[0., 10.], azi=azi, aot_refs=[0., 0.1, 0.3])
    rray, rdiff = light_lut.Rray, light_lut.Rdiff_lut
    np.testing.assert_array_equal(rray.azi, azi)
    assert np.isfinite(rray).all() and (rray > 0).all()
    assert np.isfinite(rdiff).all() and (rdiff > 0).all()
    # aerosols add path reflectance in the visible
    vis = dict(wl=slice(400, 700))
    assert (rdiff.sel(aot_ref=0.3, **vis) > rdiff.sel(aot_ref=0., **vis)).all()


def test_lut_preparation_transmittance(light_lut):
    light_lut.lut_preparation(sza=[20., 60.], vza=[0.], azi=[90.], aot_refs=[0., 0.5])
    t_ed = light_lut.trans_Ed
    assert ((t_ed > 0) & (t_ed <= 1)).all()
    # lower transmittance for a longer path and more aerosols
    assert (t_ed.sel(sza=60) < t_ed.sel(sza=20)).all()
    assert (t_ed.sel(aot_ref=0.5) < t_ed.sel(aot_ref=0.)).all()


def test_aerosol_combination(light_lut):
    """A mixture is between its pure models; the order of the models does not matter."""
    kwargs = dict(sza=[40.], vza=[0.], azi=[90.], aot_refs=[0.3])
    models = lut_module.AEROSOL_MODELS
    rdiff = {}
    for name, comb in [('COAV', [0, 1, 0, 0, 0, 0]), ('MACL', [0, 0, 0, 1, 0, 0]),
                       ('mix', [0, 0.5, 0, 0.5, 0, 0])]:
        light_lut.lut_preparation(aerosol_combination=xr.DataArray(comb, coords={'model': models}),
                                  **kwargs)
        rdiff[name] = light_lut.Rdiff_lut.squeeze()
    np.testing.assert_allclose(rdiff['mix'], 0.5 * (rdiff['COAV'] + rdiff['MACL']), rtol=1e-5)


def test_wind_weights():
    nodes = [0.5, 2., 4., 8.]
    w = wind_weights(2., nodes)                          # a node: one weight of 1, the other nodes dropped
    np.testing.assert_array_equal(w.wind, [2.])
    np.testing.assert_array_equal(w, [1.])
    w = wind_weights(3., nodes)
    np.testing.assert_allclose(w.sel(wind=[2., 4.]), [0.5, 0.5])
    wind = xr.DataArray([1., 6., 20.], dims='time', coords={'time': [0, 1, 2]})
    w = wind_weights(wind, nodes)                        # 20 m s-1 clipped to the last node
    assert w.dims == ('wind', 'time')
    np.testing.assert_allclose(w.sum('wind'), 1)
    np.testing.assert_allclose((w * w.wind).sum('wind'), [1., 6., 8.])
    with pytest.raises(ValueError):
        wind_weights(xr.DataArray([np.nan, 2.], dims='time'), nodes)


def test_lut_preparation_wind(light_lut):
    """Linear interpolation in wind speed: exact at the nodes, in between elsewhere, and a wind per
    measurement gives the same result as a scalar wind for each measurement."""
    kwargs = dict(vza=[0.], azi=[90.], aot_refs=[0., 0.2])
    rdiff = {}
    for wind in [0.5, 2., 4.]:
        light_lut.lut_preparation(wind=wind, sza=[40.], **kwargs)
        rdiff[wind] = light_lut.Rdiff_lut.squeeze()
    nodes = light_lut.aero_lut.wind.values                 # [0.5, 4]
    weight = (2. - nodes[0]) / (nodes[1] - nodes[0])
    np.testing.assert_allclose(rdiff[2.], (1 - weight) * rdiff[0.5] + weight * rdiff[4.], rtol=1e-6)
    assert not np.allclose(rdiff[0.5], rdiff[4.])        # the wind matters (sky and Sun reflection)

    time = {'time': [0, 1]}
    sza = xr.DataArray([40., 40.], dims='time', coords=time)
    wind = xr.DataArray([0.5, 2.], dims='time', coords=time)
    light_lut.lut_preparation(wind=wind, sza=sza, **kwargs)
    np.testing.assert_allclose(light_lut.Rdiff_lut.isel(time=0).squeeze(), rdiff[0.5], rtol=1e-6)
    np.testing.assert_allclose(light_lut.Rdiff_lut.isel(time=1).squeeze(), rdiff[2.], rtol=1e-6)
    assert ((light_lut.trans_Ed > 0) & (light_lut.trans_Ed <= 1)).all()
    assert 'wind' not in light_lut.Rdiff_lut.dims and 'wind' not in light_lut.trans_Ed.dims


def test_toa_lut_cache(light_lut):
    lut_module.TOA_LUT_CACHE.clear()
    kwargs = dict(sza=[30.], vza=[0.], azi=[100.], aot_refs=[0.1])
    light_lut.lut_preparation(**kwargs)
    size = len(lut_module.TOA_LUT_CACHE)
    assert size > 0
    LUT(lut_file=LUT_FILE_BACKUP).lut_preparation(**kwargs)    # new object, same tables: no new entry
    assert len(lut_module.TOA_LUT_CACHE) == size
    assert all(key[0] == str(LUT_FILE_BACKUP) for key in lut_module.TOA_LUT_CACHE)


def test_toa_lut_cache_full(light_lut, monkeypatch):
    """Regression: with a full cache, adding the missing tables of a call must not remove the tables of
    the same call read from the cache."""
    lut_module.TOA_LUT_CACHE.clear()
    monkeypatch.setattr(lut_module, 'TOA_LUT_CACHE_SIZE', 2)
    models = light_lut.aero_lut.model.values[:3]
    wind = float(light_lut.aero_lut.wind[0])
    light_lut.toa_lut(wind, models[:1], [90.])
    light_lut.toa_lut(wind, models[2:3], [90.])          # cache full: [model 0, model 2]
    toa = light_lut.toa_lut(wind, models, [90.])         # model 1 missing: model 0 removed from the cache
    np.testing.assert_array_equal(toa.model, models)
    assert len(lut_module.TOA_LUT_CACHE) == 2
    lut_module.TOA_LUT_CACHE.clear()


@requires_full_lut
@pytest.mark.parametrize('azi', [[0.], [45.], [360.]])
def test_full_lut_azimuth_nodes(azi):
    full = LUT(lut_file=FULL_LUT)
    assert str(full.lut_file) == FULL_LUT
    full.lut_preparation(sza=[30.], vza=[0., 10.], azi=azi, aot_refs=[0., 0.1])
    assert np.isfinite(full.Rray).all() and (full.Rray > 0).all()
    assert np.isfinite(full.Rdiff_lut).all() and (full.Rdiff_lut > 0).all()
