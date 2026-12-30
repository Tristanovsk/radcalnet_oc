'''
Atmospheric components of the simulation: aerosol model retrieval and miscellaneous radiometric utilities
(see :doc:`/methods`). The gaseous transmittance and its coupling with the scattering are in the package
``gasabs`` (moved from this module in radcalnet_oc 1.3); their former names here are deprecated aliases.
'''

import os

import numpy as np
import xarray as xr

from scipy.optimize import least_squares

import logging
import warnings

import gasabs

from .config import load_config

logger = logging.getLogger(__name__)

opj = os.path.join


# --------------------------------------------------
# settings of the configuration (see radcalnet_oc.config)
# --------------------------------------------------
config = load_config()

AEROSOL_MODELS = config['settings']['aerosol_models']
AEROSOL_COMBINATION = config['settings']['aerosol_combination']
NETCDF_ENGINE = config['processor']['netcdf_engine']
# absorption of O2: 'reptran' (REPTRAN fine table) or 'lbl' (line by line in the O2-B and O2-A bands)
O2_MODELS = gasabs.O2_MODELS
O2_MODEL = config['settings'].get('o2_model', 'lbl')
# coupling of the gaseous absorption with the scattering (GasCoupling): 'path_length' (photon path-length model,
# default), 'effective_air_mass' (per-window effective air masses) or 'decoupled' (direct-beam air mass for all
# the terms)
GAS_COUPLINGS = ('decoupled', 'effective_air_mass', 'path_length')
GAS_COUPLING = config['settings'].get('gas_coupling', 'path_length')
GAS_COUPLING_FILE = gasabs.GAS_COUPLING_ETA_FILE
GAS_COUPLING_PPLD_FILE = gasabs.GAS_COUPLING_PPLD_FILE


class ConfiguredGaseousTransmittance(gasabs.GaseousTransmittance):
    '''
    ``gasabs.GaseousTransmittance`` whose default ``o2_model`` is the setting ``o2_model`` of the radcalnet_oc
    configuration (``'lbl'`` by default), as before the move of the gas code to ``gasabs``.
    '''
    DEFAULT_O2_MODEL = O2_MODEL


# names of the gas code moved to gasabs (radcalnet_oc 1.3): deprecated aliases, to be removed in a later release
_MOVED = {'Gases': gasabs.Gases,
          'O2LineByLine': gasabs.O2LineByLine,
          'GasCoupling': gasabs.GasCoupling,
          'GaseousTransmittance': ConfiguredGaseousTransmittance,
          'path_length_transmittance': gasabs.path_length_transmittance,
          'path_length_transmittance_mixture': gasabs.path_length_transmittance_mixture,
          'S2_MIN': gasabs.S2_MIN,
          'O2_LBL_FILE': gasabs.O2_LBL_FILE}


def __getattr__(name):
    if name in _MOVED:
        warnings.warn(f'radcalnet_oc.kernel.{name} is deprecated: use gasabs.{name}',
                      DeprecationWarning, stacklevel=2)
        return _MOVED[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


class Aerosol:
    '''
    Retrieval of the proportions of the aerosol models from the spectral aerosol optical thickness (AOT).

    The normalized AOT measured (e.g. by AERONET) is fitted with a mixture of the normalized AOT spectra of
    three OPAC models (desert ``DESE_rh70``, maritime clean ``MACL_rh70`` and water-soluble ``WASO_rh0``)
    by bounded least squares (see :ref:`methods-aerosol`).

    Example::

        aerosol = Aerosol(naot, process.lut.naot_lut)
        aerosol.process()
        process.execute(aerosol_combination=aerosol.model_db.aerosol_combination)

    :ivar model_db: :py:class:`xarray.Dataset` set by :py:meth:`process`, with ``aerosol_combination``
        (dimensions ``time``, ``model``) and the residual ``cost`` of the fit
    '''

    def __init__(self,
                 naot_db,
                 naot_lut,
                 wl_dimension="wl_aeronet",
                 ):
        r'''
        :param naot_db: normalized aerosol optical thickness
            :math:`\tau_a(\lambda)/\tau_a(\lambda_{ref})`, :py:class:`xarray.DataArray` with a ``time``
            dimension and a spectral dimension; missing values are interpolated along the wavelengths, then
            time (the number of spectra without any value is logged at ``WARNING`` level); those left at the edges
            are not used in the fit
        :param naot_lut: normalized aerosol optical thickness of the aerosol models (dimensions ``model``,
            ``wl``), e.g. ``LUT().naot_lut``
        :param wl_dimension: name of the spectral dimension of ``naot_db``
        '''

        self.naot_db = naot_db.rename({wl_dimension: "wl"})
        self.wl = self.naot_db.wl

        # replace NaN for further least_square optimization
        self.naot_db = self.naot_db.interpolate_na('wl')
        if "time" in self.naot_db.dims:
            empty = self.naot_db.isnull().all('wl')
            if bool(empty.any()):
                logger.warning(f'aerosol mixture: {int(empty.sum())} of {empty.size} AOT spectra missing, '
                               f'interpolated or taken from the nearest time')
            self.naot_db = self.naot_db.interpolate_na('time')
            # first or last spectra missing: nearest spectrum
            if bool(empty.any()) and not bool(empty.all()):
                nearest = self.naot_db.interpolate_na('time', method='nearest', fill_value='extrapolate')
                self.naot_db = self.naot_db.where(~self.naot_db.isnull().all('wl'), nearest)

        # get normalized aot for aerosol model fitting
        self.naot_lut = naot_lut
        self.naot_lut_all = naot_lut_all = self.naot_lut.interp(wl=self.wl, method='quadratic')

        # naot_lut is used to fit the proportion of each model
        self.naot_lut = np.array([naot_lut_all.sel(model="DESE_rh70"),
                                  naot_lut_all.sel(model="MACL_rh70"),
                                  naot_lut_all.sel(model="WASO_rh0")])

    def func_aero(self, fcoef, n_aot):
        '''
        Normalized AOT spectrum of a mixture of the three aerosol models.

        :param fcoef: proportions of the three models (normalized to a sum of 1)
        :param n_aot: normalized AOT spectra of the three models, array of shape (3, number of wavelengths)
        :return: normalized AOT spectrum of the mixture
        '''
        fcoef = fcoef / np.sum(fcoef)
        sim = fcoef[0] * n_aot[0] + fcoef[1] * n_aot[1] + fcoef[2] * n_aot[2]
        return sim

    def cost_func(self,
                  fcoef,
                  n_aot_lut,
                  naot_mes):
        '''
        Residuals of the fit of the aerosol models.

        :param fcoef: proportions of the three models
        :param n_aot_lut: normalized AOT spectra of the three models
        :param naot_mes: measured normalized AOT spectrum
        :return: measured minus simulated normalized AOT, for each wavelength
        '''
        sim = self.func_aero(fcoef, n_aot_lut)
        return naot_mes - sim

    def process(self
                ):
        '''
        Retrieve the proportion of each aerosol model for each time of ``naot_db``.

        The proportions are bounded between 0 and 1 and normalized to a sum of 1; the models not fitted
        are set to 0. The result is stored in ``model_db``, with the models of ``config.yml``
        (``settings: aerosol_models``) as ``model`` coordinate.
        '''

        xarr = []
        for time, naot in self.naot_db.groupby('time'):
            naot = naot.squeeze().values
            valid = np.isfinite(naot)
            if valid.sum() < 3:
                raise ValueError(f'aerosol mixture: fewer than 3 valid AOT bands at {time}')
            p0 = [0., 0.5, 0.5]
            res = least_squares(self.cost_func, p0,
                                args=(self.naot_lut[:, valid], naot[valid]),
                                bounds=([0, 0, 0], [1, 1, 1]))
            res.x = res.x / np.sum(res.x)
            # results are time, the proportion of each aerosol model, array ends with the remaining cost
            xarr.append([time, 0, 0, res.x[0], res.x[1], 0, res.x[2], res.cost])
            # xarr.append([time,0,0,0,1,0,0,res.cost])
        xarr = np.array(xarr)

        self.model_db = xr.Dataset(data_vars=dict(aerosol_combination=(['time', 'model'], xarr[:, 1:-1].astype(float)),
                                                  cost=('time', xarr[:, -1].astype(float)),
                                                  ),
                                   coords={'time': xarr[:, 0],
                                           'model': AEROSOL_MODELS})


class CamsParams:
    '''
    Name and resolution of a CAMS parameter.

    :param name: name of the CAMS variable
    :param resol: spatial resolution
    '''

    def __init__(self,
                 name,
                 resol):
        self.name = name
        self.resol = resol


class Misc:
    '''
    Miscellaneous utilities.
    '''

    @staticmethod
    def get_pressure(alt, psl):
        r'''
        Pressure at a given altitude, from the barometric formula
        :math:`P(z) = P_{sl}\,(1 - 0.0065\, z / 288.15)^{5.255}`.

        :param alt: altitude (m), float or array (NaN are set to 0)
        :param psl: pressure at sea level (hPa)
        :return: pressure at the given altitude (hPa)
        '''

        palt = psl * (1. - 0.0065 * np.nan_to_num(alt) / 288.15) ** 5.255
        return palt

    @staticmethod
    def transmittance_dir(aot, air_mass, rot=0):
        r'''
        Direct (beam) transmittance :math:`\exp\left[-(\tau_r + \tau_a)\, m\right]`.

        :param aot: aerosol optical thickness
        :param air_mass: air mass of the path
        :param rot: Rayleigh optical thickness
        :return: direct transmittance
        '''
        return np.exp(-(rot + aot) * air_mass)

    @staticmethod
    def air_mass(sza, vza):
        r'''
        Air mass of the Sun-surface-sensor path, :math:`1/\cos\theta_v + 1/\cos\theta_s`.

        :param sza: solar zenith angle (deg)
        :param vza: viewing zenith angle (deg)
        :return: air mass
        '''
        return 1 / np.cos(np.radians(vza)) + 1 / np.cos(np.radians(sza))

    @staticmethod
    def earth_sun_correction(dayofyear):
        r'''
        Earth-Sun distance correction factor :math:`d^2 = (\bar{d}/d)^2` of the mean solar irradiance.

        :param dayofyear: day of year (1--366)
        :return: correction factor, to multiply the solar irradiance at mean Earth-Sun distance by
        '''
        theta = 2. * np.pi * (dayofyear - 1) / 365
        d2 = (1.00011 + 0.034221 * np.cos(theta) + 0.00128 * np.sin(theta) +
              0.000719 * np.cos(2 * theta) + 0.000077 * np.sin(2 * theta))
        return d2


class Radiometry():
    '''
    Radiometric conversions.
    '''

    def __init__(self):
        # ---------------------------------------------
        #      PARAMETERS
        # Planck constant in J s or W s2
        '''
        Set the product of the Avogadro number, the Planck constant and the speed of light.
        '''
        h = 6.6260695729e-3  # d-34
        # light speed in m s-1
        c = 2.99792458e0  # d8
        # Avogadro Number in mol-1
        Avogadro = 6.0221412927e0  # d23
        self.Ahc = Avogadro * h * c
        # ---------------------------------------------

    def PAR(self,
            Ed: xr.Dataset):
        r'''
        Instantaneous photosynthetically available radiation from a downwelling irradiance spectrum,
        :math:`\mathrm{PAR} = \frac{1}{N_A h c}\int_{400}^{700} \lambda\, E_d(\lambda)\, d\lambda`.

        Typical values above the surface: 1500--2000 µmol photons m-2 s-1 in full sunlight,
        200--500 µmol photons m-2 s-1 on an overcast day or in the morning or evening.

        :param Ed: downwelling irradiance (mW m-2 nm-1), :py:class:`xarray.DataArray` with a ``wl``
            dimension (nm)
        :return: PAR (µmol photons m-2 s-1), numpy array
        '''

        wl_range = slice(400, 700)
        Ed_par = Ed.sel(wl=wl_range).squeeze()

        #
        # Ed_par.integrate('wl').values

        # in mol photon m-2 s-1
        PAR_d = ((Ed_par.wl * Ed_par).integrate('wl') / self.Ahc)
        # conversion in µmol photon m-2 s-1
        PAR_d = 1e-6 * PAR_d
        return PAR_d.values
