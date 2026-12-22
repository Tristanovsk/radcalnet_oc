# Gaseous absorption coupled with scattering: SOS-ABS simulations and fit

Scripts of the parameterisation of the gaseous transmittance of each term of the TOA signal (path reflectance,
water-leaving term, irradiance) used by `radcalnet_oc.kernel.GasCoupling` (methods page of the documentation,
section *Coupling of absorption and scattering*). They are not part of the package.

## Requirements

- radcalnet_oc (development install) and its dependencies.
- The SOS-ABS radiative transfer code and its Python wrapper `sosabs`
  (`RadiativeTransferCode-SOS`, set `SOS_ABS_ROOT`, default `/DATA/git/vrtc/RadiativeTransferCode-SOS`;
  `pip install -e $SOS_ABS_ROOT/python`), only to run the simulations (`make_luts.py`). Its CKD coefficients
  (`fic/COEFF_CKD/ckd_5cmm1.nc`, 5 cm-1) start at 364 nm.
- The simulations, about 1 GB: `data/v2` (684-990 nm, 0.3 GB) and `data/v3` (rest of 364-2500 nm, 0.7 GB),
  plus `data/` for v1, in `$SOS_ABS_DATA`, else in a folder `data/` next to the scripts, else in
  `/data/sos_abs_coupling` (development machine; no symbolic link in the repository, which `pip install -e .` would
  follow). `SOS_ABS_V3` overrides the location of v3.

## Steps

1. **Simulations** (SOS-ABS, maritime aerosols, US62 profile, 1013 hPa, Cox-Munk 5 m s-1, Lambertian water;
   with and without absorption, and the direct-beam transmittance versus air mass):

   ```bash
   python make_luts.py v2 data/v2 8     # 684-990 nm: H2O 0.5-4 g cm-2, SZA 20-70 deg, AOT(550) 0.05-0.4
   python make_luts.py v3 data/v3 8     # 364-2500 nm outside 684-990 nm, absorbing CKD intervals only
   ```

2. **Fit, 684-990 nm** (tables shipped in the package, `radcalnet_oc/data/auxdata`):

   ```bash
   python coupling.py fit data/v2 ../../radcalnet_oc/data/auxdata/gas_coupling_eta.csv  # effective air mass
   python ppld.py fit data/v2 ../../radcalnet_oc/data/auxdata/gas_coupling_ppld.csv     # photon path-length model (default)
   python ppld_eval.py                                                                    # band-level comparison of the models
   ```

3. **Full range, 364-2500 nm** (candidate, not used by the package yet):

   ```bash
   python fullrange.py fit                  # -> gas_coupling_ppld_full.csv (19 windows, 57 models)
   python build_fullrange_notebook.py       # notebook/research/radcalnet_oc_gaseous_coupling_350_2500nm.ipynb
                                            # and conclusions_fullrange.md
   ```

4. **Surface altitude and NO2** (sets for gasabs / GRS, set up 2026-12-13; need `gas_profile.py` and
   `sos_parts.py` of SOS-ABS `python/tools`, SOS-ABS master >= ceea840):

   ```bash
   python make_luts_altitude.py check|run|assemble   # v2/v3/v5 settings over a surface at 1.5 / 3 / 4.5 km
                                                      # (profile cut at z0), 96 channels -> data/alt/z<z0>
   python make_luts_no2.py check|run|assemble|fit    # NO2 alone in the stratosphere, 0-1 km or 2-5 km:
                                                      # eta of R0, A, Ed -> gas_coupling_no2.csv
   ```

5. **Window 698-712 nm** (OLCI Oa11, MSI B5; gap of set v2, run on 2026-12-22 with SOS-ABS e29919f, results in
   `/data/sos_abs_coupling/v2_700`): same grid and parameters as v2, every 0.5 nm, with some v2 wavelengths as a check:

   ```bash
   SOS_ABS_ROOT=<compiled checkout> python run_700.py data/v2_700 data/v2_700/cache 16   # 6400 runs, 23 min
   python bridge.py data/v2_700                                      # same results as v2 at the common wavelengths
   python fit_700.py data/v2_700 H2O-700 698 712 h2o700.csv H2O-720   # rows of gasabs gas_coupling_ppld_h2o700.csv
   ```

6. **Slides** (optional): `slides/extract_figures.py` extracts the figures of the executed notebook,
   `slides/make_slides.js` builds the deck (generated files ignored).

## Tracked results

- `gas_coupling_eta_v1.csv`: first effective-air-mass fit (v1 simulations), kept for reference.
- `gas_coupling_ppld_full.csv`: candidate full-range table (same format as `gas_coupling_ppld.csv`). Before
  adopting it (ROADMAP task 14): keep O3-VIS and CO2 1600 nm decoupled, and decide on the CH4 windows, fitted
  on the total transmittance while the package couples only H2O and the background gases
  (`GaseousTransmittance.COUPLED_GASES`).
- `conclusions_fullrange.md`: conclusions of the full-range study.
