# Changelog

All notable changes to radcalnet_oc are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.5.0] - 2026-12-30

**The products change at 698-712 nm** (OLCI Oa11, Sentinel-2 B5...) with the default `gas_coupling='path_length'`; the
other wavelengths are unchanged. **The direct glint changes in the O2 bands**, and `E0` and `Ed` by less than 0.1 % (below).

### Added
- `Spectral.convolve` and `convolve2`: argument `E0`, to weight a reflectance by the solar irradiance, as the band
  reflectance of a sensor (up to 0.8 % on the Sentinel-2 bands for clear water). The default is unchanged.

### Changed
- `gasabs>=0.5,<0.6` (was `>=0.2,<0.5`): the default photon path-length table is `gas_coupling_ppld_h2o700.csv`, with a
  window at 698-712 nm, where the transmittance of the direct beam was used for the scattered light. Clear-water template,
  10 nm band at 709 nm: `Rtoa` and `Ratm` up to +1.8 %; 10 nm products at 700 nm: `Ratm` up to
  +4.4 %, `Rtoa` up to +4.0 % (measurements of the verification kit, VEIT); 687 nm, whose response reaches the window: +0.02 %.
  `gas_coupling='effective_air_mass'` and `'decoupled'` are unchanged. The attribute `gas_coupling_table` of the products
  gives the table. Regression reference updated.
- Verification kit: reference made again with radcalnet_oc 1.5.0 and invRrs 1.6.2 (was 1.2.0 and 1.4.0); 10 of the 11
  measurements of 10 March 2025 are kept, the fit of the other one does not converge with invRrs 1.6. Absolute tolerance
  of 2e-3 for `spm_norm_invrrs`, not well constrained in clear water and sensitive to the version of scipy.

### Fixed

- `compute_sunglint`: the glint is attenuated by the gaseous transmittance of the whole Sun-surface-sensor path (`Tg_du`),
  as documented, and no more by the product of the one-way transmittances, too low in the O2 bands computed line by line.
  10 nm products: `Rglint` up to +2.7 % at 690 nm and +2.5 % at 760 nm, `Rtoa_glint` up to +0.8 %; at 2.5 nm of
  resolution, up to +8.7 % and +2.2 % at 761 nm. `Rtoa` and the bands without O2 absorption are unchanged.
- `Misc.earth_sun_correction`: the day angle of Spencer (1971) is null on 1 January (`2 pi (J - 1) / 365`, was one day
  off): `D2`, `E0` and `Ed` up to 0.06 %; the reflectances are unchanged.
- **A missing AOT, or an AOT above 0.8, in one measurement removed the water-leaving signal of all the measurements
  simulated with it**: `Rtoa` was equal to `Ratm`, without a message (one AOT missing out of 3, clear-water template:
  -20 % at 443 nm for the others). The spectra are now interpolated independently (`lut.interp_wl`): the measurement
  concerned is NaN, the others are unchanged. `Ed` of a measurement without AOT is NaN (was taken from its neighbours), and
  a spectrum without any valid `Rrs` gives a NaN `Rtoa` (was `Ratm`). The missing AOT are masked explicitly: with scipy 1.17,
  the interpolation in time and AOT gave them the value of a node of the table.
- AOT between 0.8 and the maximum of the look-up table (1.5) is simulated. `Process.check_inputs` logs the number of
  measurements without AOT or `Rrs`, or out of the range of the look-up tables. Azimuths out of 0-360 deg are folded.
- `aerosol_combination`: an error is raised for proportions that are negative, missing or do not sum to 1; tuples are
  accepted (they were ignored, and the former mixture used), as well as an explicit message for the models
  that the light look-up table does not have.
- `make_products`: the monthly cache is completed when the period is extended (a month cached for 10 days gave these 10
  days only); the cache and the daily files made with other settings (versions, look-up table, options, glint
  statistics) raise an error instead of being mixed; new filter settings are applied to the filtered files already
  written; months or chunks of one measurement are kept; the exit status is 1 when a month failed.
- `uncertainty_budget`: uses the `Rrs_name` of the process; a perturbation shortened by a bound of the input (small AOT,
  wind close to the limits of the tables) is scaled to the full uncertainty; clear error without any term.
- `Process.lut_preparation` and `get_downwelling_irradiance`: one spectrum per measurement, identical to the `Ed` of
  `execute` (was a table of rounded sun zenith angles, without the surface pressure).
- `Aerosol`: bands missing at the edges are left out of the fit (was "Residuals are not finite"), and the number of
  missing spectra is logged.
- `toa_lut_doi` is `unknown` for a look-up table other than the one of the Zenodo record.
- invRrs 1.5 is the minimum version (sediment shape `atd_ext:0.5`), numpy 2.0 the minimum version of `requirements.txt`.
- Documentation: Gram-Charlier equation (sign of c30, axes of c40 and c04), whitecap term of the total uncertainty, link
  to the section on the spectral convolution.

- `Reconstruction.reconstruct`: the warning on the fits stopped by `max_nfev` said "last values kept"; it now says
  that the values of the last iteration are returned with `success=False`. `products.simulate_month` drops these
  measurements and those not fitted (too few bands, sun too low), and now logs how many of each (INFO).

## [1.4.0] - 2026-12-20

The values of the products are unchanged (`Rtoa`, and the direct glint and its uncertainty of the isotropic
`'cm_iso_mix'` statistics; the whitecaps are computed only on request); the descriptions of `Rglint_unc` and
`glint_uncertain` name the fourth member of the glint ensemble `s2_aeronet_2026`.

### Added
- Whitecaps: `Process.compute_whitecaps(model='dierssen2019')` (or `Process.execute(whitecaps=...)`) adds the
  reflectance of the foam, absent from the look-up tables: `whitecap_coverage` (2.95e-6 U^3.52, Monahan and
  O'Muircheartaigh 1980, wind of each measurement), `Rwc_surface` (coverage times the effective foam reflectance of
  `coxmunk.foam`, 0.22 in the visible times the spectral factor of Dierssen 2019 or Frouin et al. 1996), `Rwhitecaps`
  (TOA: Lambertian surface term attenuated as the water-leaving term, `Tg_w tra_u Tra_d`; not included in `Rtoa`
  nor `Rtoa_glint`) and `Rwhitecaps_unc` (100 % of the term by default, `WHITECAP_UNC`: scatter of the coverage,
  Gordon and Wang 1994). At 10 m/s the foam is 2.2e-3 at the surface in the visible, 1.4e-3 at 865 nm and 1.4e-4 at
  2190 nm. New section "Whitecaps" in the methods.
- `uncertainty.uncertainty_budget(whitecaps=True)`: term `u_whitecaps` (`Rwhitecaps_unc`) when the whitecaps were
  computed.

### Changed
- The glint uncertainty and the glint flags come from the `coxmunk` package (`coxmunk.uncertainty`, new dependency,
  coxmunk >= 1.11.0 for the foam model `coxmunk.foam`), where they were moved from `radcalnet_oc.coxmunk`:
  `glint_uncertainty`, `glint_flags`, `flag_attrs`, `uncertain_attrs` and the settings (`GLINT_FLAGS`, `GLINT_LEVELS`,
  `GLINT_ANGLE_MIN`, `GLINT_ENSEMBLE`, `WIND_UNC`, `GLINT_UNC_THRESHOLD`) keep their names in `radcalnet_oc.coxmunk`,
  and `glint_uncertain` is added. Same values (`Rglint_unc` identical to 1e-17). `GLINT_ENSEMBLE` is now a tuple of
  keyword dicts (the retuned mixture is the coxmunk preset `'s2_aeronet_2026'`); `(stats, kwargs)` pairs are still
  accepted. The descriptions of `Rglint_unc` and `glint_uncertain` name the fourth member `s2_aeronet_2026` instead of
  `cm_iso_mix`.
- `Process.compute_sunglint`: the glint uncertainty is computed in one vectorized call over the times and the
  viewing angles.
- `scripts/s2_toa_matchup/residual_budget.py`: spectral factor of the foam from `coxmunk.foam` (Dierssen 2019) at
  the band centres: 1.01, 1.00, 0.90, 0.64, 0.13 and 0.064 at 443, 560, 665, 865, 1610 and 2190 nm, instead of
  1, 1, 0.889, 0.645, 0.15 and 0.10 (Frouin et al. 1996 / SeaDAS); the whitecaps of B11 and B12 are 16 and 36 %
  smaller.

### Fixed
- `coxmunk.Sunglint`, directional statistics `'cm_dir'` and `'bh2006'`: Gram-Charlier density of Munk (2009) Eq. 2
  with the coefficients of Cox and Munk and Bréon and Henriot (first index crosswind): the upwind and crosswind
  peakedness `c04` and `c40` were on the wrong axes and the `c30` skewness term had the wrong sign (the glitter
  shifted upwind). Same density as coxmunk 1.10.0. The products are unchanged: they use the isotropic
  `'cm_iso_mix'` and an isotropic uncertainty ensemble. The unused Cox and Munk (1956) branch (`if False`) is removed.

## [1.3.2] - 2026-12-13

### Changed
- `gasabs>=0.2,<0.5` (was `<0.4`): gasabs 0.4.0 (13 December 2026) adds the setting `h2o_model` of
  `GaseousTransmittance`, whose default (`'mean_tau'`) reproduces the transmittances of gasabs 0.3 bit for bit;
  radcalnet_oc does not set it, so its products are identical with gasabs 0.2, 0.3 and 0.4.

## [1.3.1] - 2026-12-13

### Changed
- `gasabs>=0.2,<0.4` (was `<0.3`): gasabs 0.3.0 (PyPI, 12 December 2026) only adds `gasabs.H2OReptran` and its
  table; the classes and tables used by radcalnet_oc are unchanged, so the transmittances and products are
  identical with gasabs 0.2 and 0.3. radcalnet_oc can now be installed alongside packages that require gasabs 0.3
  (hGRS 2.2 accepts `>=0.2,<0.4`).

## [1.3.0] - 2026-12-12

The gaseous absorption is in the package `gasabs` (roadmap 2027): the transmittances and the TOA simulation are
unchanged. Two changes give product values different from 1.2.0: the total uncertainty includes the model gap
`u_model` by default (`uncertainty_budget(..., model=False)` gives the budget of 1.2.0), and the sediment n_i shape
of the Rrs reconstruction is pinned to `'atd_ext:0.5'` (1.2.0 used the default of the installed invRrs, `'wl_a_sed'`
with invRrs 1.4.0). The release set 2027.1 (consistency only) will use a later version.

### Added
- Verification kit of the RadCalNet-OC products (`docs/source/tutorials/data/verification`), for engineers who
  install, port or operate the production chain: input file of 28 AERONET-OC measurements of AAOT (VEIT) on
  10 March, 2 April and 2 July 2025 (sunglint filter: all kept, 1 of 7 kept, none kept), reference daily products and
  their glint-filtered copy (radcalnet_oc 1.2.0, invRrs 1.4.0, full TOA LUT), `run_chain.py` (steps of
  `make_products` on an input file) and `check_products.py` (files, times and variables against the reference with
  tolerances; numpy / pandas / xarray only, so it also checks another implementation), README in plain language.
  Tutorial *End-to-end verification of the RadCalNet-OC products* (`radcalnet_oc_verification.ipynb`), maintainer
  script `scripts/verification/make_kit.py`, tests `tests/test_verification.py` (the end-to-end run needs the full
  TOA LUT and invRrs 1.4.0). Tutorial *Hyperspectral water reflectance from AERONET-OC with invRrs*
  (`radcalnet_oc_invrrs_reconstruction.ipynb`).
- RadCalNet-OC products in the package: module `radcalnet_oc.products` (the chain of
  `scripts/radcalnet_products/make_products.py` as functions: `simulate_month`, `to_10nm`, `write_daily`,
  `glint_ok`, `glint_filtered`, and the driver `make_products(site, level, name, start, end, odir, cache, ...)`, whose
  output folder is an argument) and console command `radcalnet_oc-products` (same options as the script; `--odir`
  required, monthly cache in `<odir>/monthly` by default). `simulate_month` also takes `vza`, `azi` and
  `return_process` (used by `statement_figures.py` instead of patching `Process`). `make_products.py` is now a thin
  wrapper that keeps its command line and its defaults (/data/radcalnet): the values of the daily files, of the
  glint-filtered copy and of the monthly cache of AAOT lev20 on 1-3 July 2025 are bitwise identical to those of the
  previous script (attributes: see Fixed).
- `radcalnet_oc.aeronet_oc.aeronet_inputs(site, level='lev20', start=None, end=None)`: input variables of the
  processor from the AERONET-OC database (moved from `scripts/s2_toa_matchup/s2_toa_matchup.py`, which imports it;
  same variables and units, plus a time selection), with an explicit error when `aeronet_oc_db` is not installed.
- Tutorials *Quick start: from AERONET-OC to the TOA signal* (`radcalnet_oc_aeronet_oc_quickstart.ipynb`: one day
  of AAOT, invRrs, aerosol mixture, sunglint and its flags, 10 nm bands, uncertainty budget) and *RadCalNet-OC
  products of an AERONET-OC site* (`radcalnet_oc_products.ipynb`: AERONET-OC database, batch processing of a month,
  content of the daily files, glint-filtered copy, full-site runs); usage page section on the products. Tests of
  `aeronet_inputs`, of the products of one day and of the command line (`tests/test_products.py`).
- Model gap in the uncertainty budget: `uncertainty_budget(..., model=True)` adds `u_model`
  (`radcalnet_oc.uncertainty.model_uncertainty`, table `data/auxdata/model_uncertainty_s2.csv`), the part of the
  Sentinel-2 matchup residual (VEIT, CORO, all glint angles) that the physical budget does not explain, per sunglint
  level (`glint_flags`: none, low, moderate, high, near specular), sun zenith class (< 40, 40-55, > 55 deg) and band,
  interpolated in log(wavelength); at 865 nm about 1-2.2e-3 without or with low glint, 1.7-2.8e-3 moderate, 5-7e-3
  high or near specular; in the blue it grows with the sun zenith angle (443 nm, low glint: 0.2 / 1.2 / 2.6e-3).
  Made by `scripts/s2_toa_matchup/residual_budget.py --glint-min 0 --model-table`. Needs `compute_sunglint`
  (glint flags); the total uncertainty now includes it by default.
- Direct and diffuse downwelling irradiance at the bottom of the atmosphere: `Process.boa_irradiance()` (after
  `execute`) adds `Edir` (unscattered solar beam on the horizontal plane, $E_0 T_g^{\downarrow}
  \exp[-(\tau_r + \tau_a)/\mu_0]$), `Ediff` (`Ed - Edir`), `Tdir`, `tau_r` and `tau_a` to `radcalnet_db` and
  returns them, e.g. for the sky / Sun irradiance ratio of above-water radiometry (AQUA3CS). With the coupled
  gaseous transmittance `Edir` is limited to `Ed` in the cores of the water-vapour bands (`Edir.attrs['n_limited']`,
  0.4 % of the samples of the clear-water template). `Process.optical_thickness()`: Rayleigh and aerosol optical
  thicknesses of the measurements (shared with `compute_sunglint`). Tests and methods docs.
- Thuillier et al. (2003) composite solar spectrum (`SolarIrradiance.thuillier2003`, file
  `data/auxdata/thuillier_2003_0.3nm.dat`, 0.3 nm sampling, 200-2397.5 nm) and option
  `solar_database='thuillier2003'` (`Process`, `--solar_database` of the command line). It is the spectrum of
  the solar irradiances of the Sentinel-2 L1C metadata: integrated over the MSI spectral responses, it
  reproduces them within 0.02 % for S2A, S2B and S2C, for the comparisons in radiance with the same $E_0$ on
  both sides.

### Changed
- Gaseous absorption moved to the package `gasabs` (roadmap 2027, decision of 8 December 2026): `Gases`,
  `O2LineByLine`, `GaseousTransmittance`, `GasCoupling`, `path_length_transmittance`,
  `path_length_transmittance_mixture` and the gas tables (REPTRAN, line-by-line O2, coupling tables eta and ppld,
  PRISMA water-vapour transmittance) are no longer in radcalnet_oc; new dependency `gasabs>=0.2,<0.3` (PyPI). Products
  unchanged (regression simulation bitwise identical). `radcalnet_oc.kernel.<name>` and
  `radcalnet_oc.GaseousTransmittance` / `GasCoupling` are deprecated aliases (DeprecationWarning, removed in 1.4);
  `kernel.ConfiguredGaseousTransmittance` keeps the default `o2_model` of the configuration. Product attribute
  `gasabs_version`. `scripts/make_o2_lbl_lut.py` moved to gasabs; the coupling fit scripts write to the gasabs
  checkout.
- Rrs reconstruction (`radcalnet_oc.reconstruction.Reconstruction`): the sediment n_i shape of invRrs is pinned
  (`ni_shape=NI_SHAPE`, `'atd_ext:0.5'`) instead of following the default of the installed invRrs (`'wl_a_sed'` in
  invRrs 1.4.0, `'atd_ext:0.5'` in its later versions); with an invRrs that does not know the shape, its default is
  used with a warning. The output records the invRrs version (with the git commit of a development install,
  `invrrs_version()`), the n_i shape actually used, the phytoplankton model, the fluorescence term actually fitted
  and the settings of the fits (attributes `invrrs_*`, `Reconstruction.provenance`); `make_products.py` copies them
  into the products. Minimum invRrs version of the `invrrs` extra: 1.3 (first with `ni_shape`).
- Documentation of `solar_database='thuillier'`: the packaged file is the ATLAS3 spectrum (SOLID
  distribution), 1.4 % above the Thuillier (2003) composite from 500 to 2400 nm; it does not reproduce the
  Sentinel-2 L1C solar irradiances.

### Fixed
- Metadata of the RadCalNet-OC products (values unchanged): the daily files of the `daily` folder, from the second
  day of each month, carried the attribute `glint_filter` of the filtered copy (attributes shared between the
  days of a month); `tcwv`, `tco3` and `tcno2` had the units of the AERONET-OC fields (cm, DU) instead of kg m-2,
  `ang_exp` and `aot865` the long name of the AOT, and `D2` the attributes of the time coordinate (now
  `aeronet_inputs` sets the attributes of the converted variables and `Process` those of `D2`).

## [1.2.0] - 2026-11-18

### Added
- Logging helper `radcalnet_oc.set_logging(level, log_file)` (module `radcalnet_oc.log`) and options
  `--log_level` and `--log_file` of the `radcalnet_oc` command.
- Tutorial *Simulate the TOA signal from user settings* (`docs/source/tutorials/radcalnet_oc_toa_simulation.ipynb`),
  first of the documentation: input built from the settings of geometry, atmosphere (AOT, aerosol models,
  gas columns), sea-surface roughness (wind) and water reflectance, options of version 1.1 (`gas_coupling`,
  `o2_model`, `rrs_extension`), direct sunglint added to `Rtoa`, provenance attributes, sensitivity
  studies and convolution with sensor bands. It replaces *TOA atmosphere radiation*.
- Direct sunglint term $T_{dir} R_{sg}$ in the TOA equation of the README and of the documentation.
- Pressure scaling of the Rayleigh scattering (`Process(rayleigh_pressure=...)`, `settings: rayleigh_pressure` of
  the configuration, `--rayleigh_pressure` of the command line, `Process.rayleigh_pressure_correction`): the
  Rayleigh reflectance of the look-up tables, computed with the Rayleigh optical thickness of 1015.2 hPa, is scaled
  as `R_ray [(P/P0)^D - 1]` with `D = dln R_ray / dln tau_r` from the wavelength nodes, and the diffuse
  transmittances by `exp(-dtau_r / 2 mu)`; validated with OSOAA runs at +/- 20 hPa (within 0.03 % of the path
  reflectance for a Rayleigh atmosphere, 0.25 % with AOT 0.1; `scripts/rayleigh_pressure`). The output attribute
  `rayleigh_pressure` records the setting.
- Direct sunglint and sunglint flags in the package (`Process.compute_sunglint`, `Process.execute(sunglint=...)`):
  TOA direct glint, glint angle, bitmask of glint levels and near-specular geometry (`GLINT_FLAGS`), uncertainty of
  the glint (ensemble of plausible slope statistics, wind +/- 1.5 m s-1) and spectral flag `glint_uncertain`
  (> 5 % of the TOA reflectance). Heavy-tailed isotropic slope statistics in `Sunglint` (`cm_iso_t`, `cm_iso_mix`)
  and core slope variance `sigma2_coef`.
- First uncertainty budget of the TOA simulation (`radcalnet_oc.uncertainty.uncertainty_budget`): inputs propagated
  through `Process` by central differences, glint term, quadrature (provisional input uncertainties).

### Changed
- The path reflectance of the TOA look-up table (`Ratm`, and the Rayleigh reflectance of the pressure scaling) is
  interpolated between the 10 wavelength nodes quadratically in log-log space (`radcalnet_oc.lut.interp_wl_loglog`)
  instead of linear space, as in GRS and hGRS. Validated with the OSOAA runs of the same configuration between the
  nodes (`scripts/wl_interpolation`): median error < 0.1 % for AOT(550) <= 0.1, 0.4 % at 900 nm and 0.6 % at 2400 nm (against -1.0 % at 450 nm, -1.2 % at
  850 nm and -4 to -9 % at 1150-1400 nm before), within 1.8 % for AOT 0.35. The TOA reflectance of the clear-water
  template changes by +0.6 % at 412 nm, +1.3 % (+1.6e-3) at 443 nm, +0.9 % at 865 nm, +7.1 % at 1240 nm and +3.8 % at
  1375 nm, within 0.4 % elsewhere; the regression reference is updated. The spectral AOT and the transmittances keep
  the quadratic interpolation in linear space (more accurate for them).
- Logging: one logger per module (`radcalnet_oc.process`, `radcalnet_oc.lut`...) under the package logger
  `radcalnet_oc`, instead of the root logger; importing the package no longer sets the level of the root logger,
  so the logging configuration of the application applies (e.g. `logging.getLogger('radcalnet_oc').setLevel(...)`
  now silences the package). The internal steps (`get LUT object`, `LUT preparation`...) are logged at `DEBUG`;
  `Process.execute` logs the settings of the simulation and its computing time at `INFO`. The logger name is added
  to the format of the command line.
- The Rayleigh scattering is scaled with the surface pressure by default (`rayleigh_pressure: true`): the TOA
  reflectance changes by about -0.06 % per hPa below 1015.2 hPa in the blue (Ratm by -0.09 % per hPa), e.g.
  -0.18 % at 412-443 nm and -0.02 % at 2190 nm for the clear-water template (1011-1014 hPa); the regression
  reference is updated (default case; the case of the settings before version 1.1 sets `rayleigh_pressure=False`
  and is unchanged). Set `rayleigh_pressure: false` to recover the previous results.
- One folder for the rendered tutorials: `docs/source/notebook` is moved to `docs/source/tutorials` (the
  pages move from `notebook/<name>.html` to `tutorials/<name>.html`); the working notebooks of
  `docs/source/tutorials/examples` are moved out of the documentation, to `examples/`, without their
  three development versions of the rendered tutorials.
- Tutorials rerun with version 1.1 (outputs of 0.0.3 or 1.0.1 before). *Sentinel-3 matchup*: the simulations
  are computed in the tutorial for each AERONET-OC measurement within 1 h of the overpass, at the geometry of the
  scene and with the direct sunglint (cached per scene), instead of being read from the monthly simulations of
  version 0.0.2 on a grid of viewing angles; VZA up to 48 deg (508 matchups instead of 375). *Gaseous transmittance*: the direct beam (line-by-line
  and REPTRAN O2) compared with the coupled transmittances of the path reflectance and of the water-leaving
  term, instead of the arbitrary scaling coefficients of H2O and CH4. *Solar irradiance* and *Downwelling
  irradiance*: total irradiance with the coupled transmittance `T_g^{E_d}` (the solar irradiance tutorial
  did not apply its gas columns and read one aerosol model of the raw transmittance table). *Sunglint*:
  `R_sg`, transmittance of the whole path `Tg_du`, Gaussian 3 nm smoothing. *Gaseous coupling*: presented
  as the study before version 1.1.

### Fixed
- `Process.execute` failed for a single measurement (time dimension of length 1) when squeezing the
  prepared look-up table.
- `Process.compute_sunglint` (and `execute(sunglint=...)`) failed for a single azimuth or viewing angle (e.g.
  nadir view): the single angles squeezed out of `Rtoa` are now squeezed from the glint variables too.

## [1.1.0] - 2026-11-15

### Added
- Traceability of the outputs: global attributes of `Process.radcalnet_db` (and of the command-line output)
  `radcalnet_oc_version` (with the git commit of a development installation, e.g. `1.0.2+g6439281.dirty`,
  `process.package_version`), `o2_model`, `gas_coupling`, `gas_coupling_table`, `rrs_extension`,
  `solar_database`, `default_wind`, `toa_lut` and `toa_lut_doi` (`Process.provenance`). The `source`
  attribute of the command-line output gives the same version.
- Regression test on reference outputs (`tests/test_regression.py`): band-averaged `Rtoa`, `Ratm` and `Ed` of
  the clear-water template with the light LUT (20 bands of 10 nm, 412-2190 nm), default settings and
  decoupled / REPTRAN O2, against `tests/data/reference_clear_water.nc` (relative tolerance 1e-4). A
  deliberate change of the results updates the reference with `python tests/reference.py`.
- Shared AERONET-OC database (`aeronet_oc_db`, optional dependency `pip install radcalnet_oc[aeronet]`):
  `Aeronet.read_site(site, level)` reads the up-to-date AERONET-OC file of a site, `Aeronet.open_site`
  returns its netCDF dataset (with `Rrs_Lwn*`), and `Aeronet().aeronet_oc_site_info` comes from the database
  catalog (all sites, Sentinel-2 tile), with the packaged table as fallback. The location of the database is
  `$AERONET_OC_ROOT` or `~/.config/aeronet_oc_db/config.toml`. The AERONET-OC tutorials open the data from the
  database (`aeronet_oc_db.open_site(site, level, legacy_names=True)`, `aeronet_oc_db.site_info(level='lev15')`)
  instead of `/DATA/AERONET/netcdf/OCv3` and `info_aeronet_oc_v15_location.csv`.
- Photon path-length model of the gaseous transmittance of the scattered light, option
  `gas_coupling='path_length'` (`--gas_coupling path_length`): per absorption window and term,
  T = (1 + s2 eta tau)^(-1/s2) with tau = -ln Tg(m) of the channel (Gamma distribution of the absorber paths,
  equivalence theorem), applied channel by channel to REPTRAN and line by line to the O2 bands with
  `o2_model='lbl'`, no smoothing needed. Coefficients `data/auxdata/gas_coupling_ppld.csv` fitted by
  `scripts/sos_abs_coupling/ppld.py` on the SOS-ABS simulations (CKD intervals decomposed into exponential
  sums); evaluation `scripts/sos_abs_coupling/ppld_eval.py`. `kernel.path_length_transmittance`,
  `GasCoupling.path_length`, `GaseousTransmittance.get_path_length_transmittance`,
  `O2LineByLine.transmittance_path_length`.
- Coupling of the gaseous absorption with the scattering, option `gas_coupling='effective_air_mass'` of
  `Process` (`--gas_coupling effective_air_mass` on the command line, `settings: gas_coupling` in the
  configuration). In seven windows of the O2-B, O2-A and H2O bands of
  684-990 nm, the transmittances of the path reflectance, of the water-leaving term and of the irradiance
  are corrected with an effective air mass or, for the path reflectance in the O2-A head and the 940 nm
  core, a single-scattering blend, with coefficients depending on the air mass, the aerosol optical
  thickness and the water vapour column (`kernel.GasCoupling`, table `data/auxdata/gas_coupling_eta.csv`,
  `GaseousTransmittance.get_coupled_transmittance`, attributes `Tg_atm`, `Tg_w`, `Tg_Ed` of `Process`).
  The coefficients are fitted on SOS-ABS coupled simulations (CKD 5 cm-1; water vapour 0.5-4 g cm-2, solar
  angles 20-70 deg, AOT(550) 0.05-0.4) and the correction is computed on the transmittance smoothed to
  5 cm-1, then applied channel by channel keeping the interval means. Band TOA reflectance error against the
  coupled simulations: from 4-57 % (decoupled) to 1-6 % in median. Scripts `scripts/sos_abs_coupling`
  (`make_luts.py`: SOS-ABS LUTs with the `sosabs` package; `coupling.py`: analysis and fit) and research
  tutorial *Gaseous transmittance: coupling with scattering*.
- Line-by-line O2 absorption in the O2-B (682.6-701.8 nm) and O2-A (754.7-775.2 nm) bands, option
  `o2_model='lbl'` of `GaseousTransmittance` and `Process` (`--o2_model lbl` on the command line,
  `settings: o2_model` in the configuration; default `'lbl'`, see Changed). The REPTRAN fine table used
  as a spectrum makes these bands too deep at sub-nanometre resolution (equivalent width at air mass 1.155:
  O2-B 1.53 against 0.82 nm, O2-A 4.42 against 3.42 nm). Table `data/lut/gases/o2_lbl_tau.nc` (1.9 MB,
  HITRAN, Voigt profiles, AFGL midlatitude summer) built by `scripts/make_o2_lbl_lut.py`; class
  `kernel.O2LineByLine`.
- `Process.Tg_du`: gaseous transmittance of the Sun-surface-sensor path, computed with the total air mass
  and used for the path reflectance and the water-leaving signal at TOA. It equals `Tg_d * Tg_u` with
  REPTRAN (results unchanged); with the line-by-line O2 it is the cell average of the whole path, since the
  lines are narrower than the cells of the LUT.
- `Spectral.from_srf`: convolution with the tabulated spectral response functions of an instrument
  (DataArray `(band, wl)`, interpolated onto the signal wavelengths; central wavelength = response-weighted
  mean; band names kept as `band` coordinate of the outputs).
- `Spectral.weights` (weight matrix of all the bands, cached per wavelength grid) and `Spectral.responses`.
- Warning when the response of a band is truncated by the wavelength range of the signal.
- Wind speed: optional input variable `wind` (m s-1, per measurement, e.g. ERA5) for the roughness of the
  sea surface; the TOA and transmittance LUTs are interpolated linearly between their wind nodes
  (`lut.wind_weights`, 0.5-16 m s-1, clipped outside), one wind node at a time so that the memory does not
  grow with the spread of the winds. Default `settings: wind: 2.` of the configuration (also for missing
  values); `wind` is written in the output. With the full LUT, the results without wind input are unchanged.
- Spectral extension of Rrs beyond the range of the input (e.g. above 1150 nm), `radcalnet_oc.water.extend_rrs`:
  semi-analytical model with the absorption of pure water (table `data/auxdata/water_coef.txt`, Pope and Fry
  1997, Kou et al. 1993), particulate backscattering fitted on the near-infrared end of the input, joined to
  its last values. Option `rrs_extension` of `Process` (`--rrs_extension`, `settings: rrs_extension`):
  `'pure_water'` (default) or `'zero'`. The fitted backscattering is written in the output (`bbp_nir`).
- Hyperspectral reconstruction of multispectral Rrs (AERONET-OC bands) with the `invRrs` model `two_modes`,
  `radcalnet_oc.reconstruction` (optional dependency, extra `[invrrs]`), 350-1150 nm, at the geometry of the
  measurement and at nadir, with the retrieved parameters and the fit residual; settings of the AERONET-OC
  chain of invRrs (unweighted fit, fixed initial values, 100 evaluations).

### Changed
- Rrs is no longer set to zero beyond the spectral range of the input (`rrs_extension='pure_water'`): Rtoa
  increases in the short-wave infrared for turbid waters (e.g. turbid template: Rrs about 1e-3 sr-1 at
  1240 nm) and is unchanged within the range of the input. The `Rrs` attribute `unit` is `sr-1` (was `-`) and
  its `source` no longer mentions an interpolation by InvRrs.
- `LUT.lut_preparation(wind=...)` interpolates between the wind nodes instead of taking the nearest one; with
  the light LUT of the package (nodes 0.5 and 4 m s-1), the default 2 m s-1 is now interpolated.
- The gaseous transmittance of the scattered light uses the photon path-length model by default
  (`settings: gas_coupling: 'path_length'`): the TOA reflectance, the path reflectance and the irradiance change in
  the O2 and H2O bands of 684-990 nm and are unchanged elsewhere. For the clear-water template (REPTRAN O2,
  10 nm bands, 5 nm in O2-B, OLCI widths in O2-A): band TOA reflectance +7 to +12 % in O2-B, +4 to +63 % in
  O2-A, +17 to +31 % at 822 and 900 nm, x2.1 to x3.0 at 940 nm; irradiance -0.2 to -1.6 %.
  `gas_coupling='decoupled'` gives the previous results.
- The O2 absorption is computed line by line by default (`settings: o2_model: 'lbl'`), closer to the CKD of
  the coupling fit (2 % against 9-18 % more absorbing for REPTRAN). Only the O2-B (682.6-701.8 nm) and O2-A
  (754.7-775.2 nm) bands change; for the clear-water template (with the path-length coupling) the mean TOA
  reflectance increases by +7 to +10 % in 686-696 nm and +14 to +16 % in 759-770 nm (+33 to +39 % in the
  O2-A head, 760-762 nm), the irradiance by +9 to +10 % and +15 to +16 %. Processing about 15 % slower.
  `o2_model='reptran'` gives the previous O2 absorption.
- `Spectral` convolutions use a single matrix product for all the bands, with the weights and prepared
  matrices cached per wavelength grid: 3-4 times faster for repeated convolutions on the same grid
  (e.g. the band variables of `run.py`), same results for `convolve` (Gaussian, < 2e-7).
- The `threshold` of `Spectral.convolve2` is a fraction of the peak response (it was an absolute value
  of the area-normalized response, i.e. a larger fraction of the peak for wider bands: 0.06 % at 5 nm FWHM,
  1 % at 100 nm, 3 % at 300 nm). Band values change by less than 2e-5 for FWHM up to 30 nm, and by up to
  4e-4 (50 nm) and 1e-3 (180 nm) for the wide bands.
- `Spectral.convolve`: a NaN of the signal only gives NaN for the bands whose Gaussian response is not
  null at this wavelength (within about 37 sigma of the band center), as for `convolve2`; a NaN anywhere
  in the signal gave NaN for all the bands before.

### Removed
- `Spectral.convolve_` and `Spectral.convolve2_` (numba per-band loops, not used since the band weights).

### Fixed
- `Sunglint`: the shadowing of the waves (Smith function) used the azimuths of the Sun and of the sensor
  relative to the Sun direction instead of the wind direction, i.e. the slope variances of a wind along the
  solar plane whatever `wazi`. Directional statistics (`cm_dir`, `bh2006`) with `wazi` other than 0 or 180
  deg change; the isotropic statistics (`cm_iso`, used by the Sentinel-2 matchups) and `wazi=0` are unchanged
  (`Sunglint.shadowing`). The two open questions of the module are settled and tested
  (`tests/test_coxmunk.py`): the isotropic `sigma2` is the total mean square slope (sigma2 / 2 per axis), and
  the wind direction turns counterclockwise from the Sun direction, as the viewing azimuth.
- `LUT.toa_lut` failed (`KeyError`) when adding the missing tables of a call to a full cache removed tables of
  the same call read from the cache.

## [1.0.2] - 2026-11-02

### Fixed
- `Process.execute` and `LUT.lut_preparation` failed (`IndexError`) with an aerosol combination varying
  with time, e.g. retrieved for each measurement with `kernel.Aerosol` (regression of 1.0.0, from the
  skipping of the aerosol models of null proportion).

### Added
- Tutorial *From AERONET-OC to top of atmosphere*: the whole chain on one day of the AAOT station
  (aerosol mixture retrieval, TOA simulation for several viewing angles, 10 nm bands, propagation of
  the uncertainty of $R_{rs}$ and of the AOT), with its input file.
- The example notebooks of the `notebook` folder are moved to `docs/source/tutorials/examples` (not
  rendered); the `notebook` folder is no longer tracked.

## [1.0.1] - 2026-10-24

### Changed
- Python >= 3.10 required (was >= 3.9, not supported by the xarray versions the code needs); the CI
  tests Python 3.10, 3.11 and 3.12.

### Removed
- Unused light transmittance LUT `transmittance_lut_opac_wind_light_v2.nc` (0.5 MB) from the package.

## [1.0.0] - 2026-10-24

First release published on PyPI (`pip install radcalnet_oc`).

### Added
- Automatic download of the full TOA look-up table (`toa_lut_opac_wind_v3.nc`, about 900 MB) from
  [Zenodo](https://doi.org/10.5281/zenodo.23394202) (record shared with GRS), MD5 checked, the first
  time the LUTs are loaded (`radcalnet_oc.config.ensure_toa_lut`); switched off with
  `zenodo: auto_download: false` or `RADCALNET_OC_NO_DOWNLOAD=1`. Without it, the light LUT of the
  package is used, with a warning.
- `radcalnet_oc.config` module and `radcalnet_oc_config` command: prints the configuration in use and
  checks the TOA LUT (exit code 1 if it is missing); `--init [DATA_ROOT]` writes the user configuration
  file; `--download` downloads the TOA LUT.
- `radcalnet_oc` command line: TOA simulation of a NetCDF time series, with optional band-averaged
  outputs (super-Gaussian spectral responses).
- In-memory cache of the TOA radiance tables shared by the `LUT` objects, and separable interpolation
  of the geometry (faster `lut_preparation`).
- Unit tests (`tests/`, about 20 s, light LUT, nothing downloaded): configuration and LUT download,
  spectral functions and responses, auxiliary data, LUT preparation, aerosol retrieval, gaseous
  transmittance, processing chain and command line.
- PyPI packaging: wheel with the light TOA LUT, the transmittance and gaseous LUTs, the auxiliary data,
  the input templates and the AERONET-OC site information; release recipe in
  [CONTRIBUTING.md](https://github.com/Tristanovsk/radcalnet_oc/blob/main/CONTRIBUTING.md) and GitHub
  workflow `pypi.yml` (trusted publishing on `v*` tags).
- GitHub Actions CI: unit tests, build and check of the package, command line run from the installed
  wheel, documentation build with warnings as errors.
- Read the Docs documentation: installation and configuration, usage, methods (radiative transfer
  equations), processing chain, tutorials (downwelling irradiance, gaseous transmittance, solar
  irradiance, TOA atmosphere radiation, Sentinel-2 and Sentinel-3 matchups, sunglint), API reference
  and this changelog.

### Changed
- Configuration read at run time: packaged defaults (`radcalnet_oc/config.yml`, no longer to be
  edited), then the user file `~/.config/radcalnet_oc/config.yml` (or `RADCALNET_OC_CONFIG`), then
  `RADCALNET_OC_DATA_ROOT` for the LUT folder. The default LUT folder is
  `~/.local/share/radcalnet_oc/lut`; set an existing one (e.g. the GRS one) with
  `radcalnet_oc_config --init /path/to/lut`.
- `LUT(lut_file=None)`: the TOA LUT of the configuration by default.
- `Process()` without input uses `template_clear_water.nc`.
- Docstrings of the whole package.

### Fixed
- TOA LUT interpolation at a node of the azimuth grid (any multiple of 5 deg, including the default
  `azi=[0]`): NaN Rayleigh reflectance and null path reflectance.
- Crash (segmentation fault or `NetCDF: HDF error`) when several `Process` or `LUT` objects were created
  in a session: the LUT files are opened once per process and shared, the solar spectra are loaded in
  memory.
- `Gamma2sigma` returned FWHM / (2 sqrt(ln 2)): Gaussian spectral responses about 1.41 times too wide.
- `GaseousTransmittance` initialized the air mass as cos(zenith) instead of 1 / cos(zenith).
- `Spectral.convolve2` / `convolve` with more than one dimension besides `wl`, and `threshold` ignored.
- Template and AERONET-OC data files missing from the package (`Aeronet()` failed after
  `pip install`).
- Version declared in a single place (`radcalnet_oc.__version__`).

## 0.0.3 - 2026-09-02 (not tagged)

### Added
- Sunglint module (`Sunglint`, Cox and Munk statistics), upward transmittance for irradiance or direct
  light.

## 0.0.2 - 2026-03-31 (not tagged)

### Added
- Multiangular option of the TOA simulation; super-Gaussian spectral functions.

## [0.0.1] - 2025-03-17

- Initial version.

[Unreleased]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.5.0...HEAD
[1.5.0]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.3.2...v1.4.0
[1.3.2]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Tristanovsk/radcalnet_oc/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Tristanovsk/radcalnet_oc/releases/tag/v1.0.0
[0.0.1]: https://github.com/Tristanovsk/radcalnet_oc/releases/tag/v0.0.1
