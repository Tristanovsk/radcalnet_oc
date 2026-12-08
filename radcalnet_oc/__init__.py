'''
radcalnet_oc: simulation of the top-of-atmosphere signal above AERONET-OC sites, for the calibration
and validation of satellite sensors over ocean and coastal waters.

The version history is given in CHANGELOG.md (History page of the documentation).
'''

__package__ = 'radcalnet_oc'
__version__ = '1.2.0'

from .lut import LUT, AuxData, SolarIrradiance, Spectral
from .kernel import Aerosol, Misc, Radiometry
from .process import Process
from .aeronet_oc import Aeronet
from .coxmunk import Sunglint, GLINT_FLAGS, glint_flags, glint_angle
from .uncertainty import uncertainty_budget, INPUT_UNC

from .log import set_logging


def __getattr__(name):
    # GaseousTransmittance and GasCoupling moved to gasabs (radcalnet_oc 1.3): deprecated aliases
    if name in ('GaseousTransmittance', 'GasCoupling'):
        from . import kernel
        return kernel.__getattr__(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
