# Roadmap of radcalnet_oc

Status: 20 December 2026 (suggested order of 4 December). The tasks are ordered from the easiest to the hardest, in
four tiers; within a tier, in the suggested order (task numbers are kept stable; new tasks take the next free number).
The validation that motivates them is in the report
[`reports/validation_roadmap_2026-11`](reports/validation_roadmap_2026-11) (Sentinel-2 L1C matchups at four AERONET-OC
sites, coupling study against SOS-ABS, computing performance).

**Main finding driving the priorities.** In the visible, the simulated TOA reflectance agrees with MSI within
-3 to 0 % (443-560 nm). Beyond 665 nm it is systematically too low by 2-3e-3, nearly flat with wavelength
(-8 % at 705 nm to -60 % at 2190 nm): the deficit decreases with the glint angle and increases with the
aerosol optical thickness.

**Update (17 November 2026), after task 10.** Most of the deficit is explained. It is direct sunglint from a
slope distribution with a heavier tail than Cox-Munk: with the heavy-tailed statistics (`cm_iso_mix`) and the
screening by the sunglint flags, the bias at 2190 nm falls from -59 to -24 % (AAOT L2.0). The AOT dependence is
mostly a seasonal confound with the glint angle (high AOT in summer, small glint angles), and thin cirrus
(observed B10) accounts for about 1e-3. The aerosol mixture is not the cause: the mixtures with enough coarse mode
contradict the measured AOT spectrum. Open: a near-infrared term of about -1e-3 at 865 nm; the blue bias
(-3 to -4 % at 443 nm), which does not follow the pressure dependence that the Rayleigh scaling predicts (task 24).

**Cross-package review (17 November 2026)** of the recent work in GRS, hGRS, invRrs and shallowat: tasks 25-29 (the pressure statistics of GRS and hGRS are in task 24).
GRS and hGRS moved their LUT wavelength interpolation to log-log space; the same change in radcalnet_oc moves
the path reflectance by 1.2-1.6 % at 443 nm and 0.3-0.5e-3 at 865 nm, in the direction of the two open residuals
of the matchups (task 25).

**Update (18 November 2026), matchups rerun with the log-log interpolation and the Rayleigh pressure scaling**
(`/data/radcalnet/matchups/sentinel2/v1.2.0` against `v1.1.0`, `scripts/s2_toa_matchup/residual_change.py`, same
scenes, AOT(550) < 0.3, glint angle > 30°). At 443 nm the simulation rises by 0.96-1.42 % (1.2-1.5e-3), of which
the pressure scaling is -0.09 to +0.33 %: AAOT L2.0 -4.21 -> -2.56e-3 (-3.0 -> -1.8 %, N = 314), Galata
-3.81 -> -2.75e-3, Section-7 L1.5 -4.88 -> -3.69e-3. The remaining blue bias now depends on the AOT: -2.5 to
-3.1 % for AOT < 0.08, about 0 % (-0.1 to +0.1 %) for 0.15-0.3 at AAOT and Galata, so it is a clean-atmosphere
term (Rayleigh, Rrs, surface), not aerosol (task 24). At 865 nm the change is only +0.13 to +0.20e-3: the
near-infrared deficit stays at -2.5e-3 (AAOT L2.0) to -7.9e-3 (Section-7) (task 10). Other visible bands move by
about 0.3 point.

**Update (22 November 2026), progress since release 1.2.0 (18 November).**
- *RadCalNet products and site documents*: daily products of an AERONET-OC site (`scripts/radcalnet_products/make_products.py`,
  nadir, 10 nm, invRrs Rrs, retrieved aerosols, direct glint with uncertainty and flags); uncertainty statements in
  LaTeX synchronised with Overleaf (`reports/ESA_official/latex`): VEIT-U revision 3 and CORO-U revision 1 on 1.2.0,
  with the recommended region of interest (`roi_selection.py`) and the sunglint-flag selection of the Sentinel-2
  matchups (`statement_figures.py`). GABU-U and the Q documents are still the converted Word versions (task 30).
- *Uncertainty budget*: model gap of the Sentinel-2 matchups per glint level and sun zenith class (`u_model`,
  task 17); physical residual budget of the matchups (`residual_budget.py`): closure in the visible, B10 floor of
  0.5e-3 = Rayleigh scattering above the water vapour, missing from the simulation (task 14), cirrus 0.2e-3 at the
  median (task 10).
- *New outputs*: direct and diffuse irradiance at the bottom of the atmosphere (`Process.boa_irradiance`, for the
  sky / Sun ratio of AQUA3CS) and the Thuillier (2003) composite solar spectrum of the Sentinel-2 L1C metadata
  (`solar_database='thuillier2003'`) for comparisons in radiance; both unreleased.
- *Full-range coupling* (task 14): end-to-end check on the Sentinel-2 matchups (B10 0.20e-3 with the candidate table
  against 0.50e-3 observed, 0 with the package table); SOS-ABS set v5 of the saturated H2O cores (1380, 1880 nm)
  done, not analysed yet.
- *O2-A* (task 26): with hGRS, the EnMAP 763.7 nm band is about 9 % low over bright land (signal-independent); about
  8 % is left over water with lbl + coupling, which no RT, aerosol, glint or chain term explains.
- *Sentinel-3* (task 31): OLCI Cal/Val monitoring notebook at TOA with 1.2 (VEIT, GABU, CORO); tutorial moved to the
  1.2 sunglint; the full three-site run is in progress.
- *Other packages*: invRrs (unreleased on its develop and feature branches) changed the default sediment n_i shape
  to `'atd_ext:0.5'` (1.4.0 has `'wl_a_sed'`) and added the Bricaud et al. (1998) phytoplankton absorption and a
  mechanistic chlorophyll fluorescence term, both opt-in (task 27); the heavy-tailed glint statistics are now also in
  the `coxmunk` package, and AQUA3CS has its own surface-to-TOA simulation and Sentinel-2 comparison (task 28);
  hGRS 2.1.0 has the solar spectrum as a setting of its L1 drivers (tsis by default, thuillier2003 available); GRS
  keeps the coupling and the pressure scaling on its study branch `feature/abs_scat_coupling` (3.2.0.dev0).

**Update (10 December 2026), OSOAA version comparison** (OSOAA_profile develop 328acd0, `docs/source/tutorials/research/version_comparison.ipynb`: 5 builds (2023, Nov 22, Dec 5, develop, develop + pseudo-spherical) x 9 cases, relative change |b/a - 1|, vza <= 60). The TOA path reflectance, the sky radiance and
Ed at 0+ at wind 2 are unchanged since the 2023 build (<= 0.03 %): the Zenodo TOA LUT and the atmo_full / off-node
runs need no rerun for code reasons, and the matchup residuals are not an OSOAA version effect. For task 33 (and the
v4.1 cross-check), the pseudo-spherical option of OSOAA (`atm_spherical=1`) gives the plane-parallel error directly:
< 0.2 % up to sza 60, 3-4 % at 440 nm and sza 80 (0.8 % at 865 nm). Wind 0 runs made before 2026-12-05 carry the
flat-sea Fresnel bug (up to 11.7 % above water at sza 80).

**Update (20 December 2026), sunglint density and whitecaps; releases 1.4.0 and coxmunk 1.10.0 / 1.11.0.**
- *Gram-Charlier density* of the directional statistics `cm_dir` and `bh2006` (radcalnet_oc `9e0a9d5`, coxmunk
  1.10.0): the upwind and crosswind peakedness were on the wrong axes and the `c30` skewness term had the wrong sign
  (the glitter shifted upwind; Munk 2009 convention now). The products are unchanged (isotropic `cm_iso_mix`). The
  slope inversion of the Sentinel-2 matchups (`glint_slope_inversion.py`, v1.3.2) changes only in its directional
  table, and the conclusion holds (heavy tails needed); the share of the geometries with a glint above 1 % of Rtoa
  at 10 m/s rises (e.g. 865 nm: 90.9 -> 100 %, tutorial `radcalnet_oc_sunglint`).
- *Whitecaps* (task 34, done): `Process.compute_whitecaps`, foam model `coxmunk.foam` (coxmunk 1.11.0, research
  notebook `whitecap_foam` of coxmunk). On the Sentinel-2 matchups the new foam spectrum changes nothing that
  matters; the coverage formula and the wind (task 29) set the term.
- *Sentinel-3* (task 31): OLCI matchups of VEIT, GABU and CORO rerun with release 1.3.2 (pinned), one site per run
  (`/data/radcalnet/matchups/sentinel3/v1.3.2`, 20 December 2026; the full three-site run exceeded its 8 GB cap).

**Suggested order (4 December 2026):** 27, the Sentinel-3 full run and tutorial rerun of 31, and the delivery of
the six site documents (30) are done.
14 (B10: the path-length model cannot represent the saturated core, 0.19 of SOS-ABS; next an explicit term for the scattering above the absorber),
then the next steps of 10 (OSOAA with the AERONET
aerosols of AAOT, inversions at GABU and CORO) and the open points of 31 (S3B spectral responses, S3A 2018 at VEIT; the VEIT monitoring with AAOT only is done); then 9
with 8 alongside, 24 and 26; then 15, 17 and 28; 33 (adjacency) with the next radiative transfer model (Tier 4).

## Tier 1: quick wins (hours to a day each)

1. ~~**Release 1.1.**~~ *Done* (1.1.0, 15 November 2026, tag `v1.1.0`). Line-by-line O2, path-length
   coupling by default, wind, spectral extension and reconstruction of Rrs, `Spectral.from_srf`,
   `aeronet_oc_db`: the 684-990 nm defaults shipped on their own, before the full-range coupling.
2. ~~**Traceability of the outputs.**~~ *Done.* Package version (and git commit of a development install), `o2_model`,
   `gas_coupling` and coupling table, `rrs_extension`, solar spectrum, default wind, TOA LUT file and DOI as
   attributes of `Process.radcalnet_db` (today only the command line writes the version). The Sentinel-2
   matchup files of November 2026 report `1.0.2` although they were made with the development defaults.
3. ~~**Regression test on reference outputs.**~~ *Done* (`tests/test_regression.py`). Clear-water template, light LUT → band TOA reflectance,
   path reflectance and irradiance compared with a reference file in CI, so that a change of the
   results (e.g. a new default) shows up as a deliberate update of the reference.
4. **Cost of the coupled transmittance.** *Profiled (November 2026), moved to task 8:* 1.3 s (7 windows) and
   2.4 s (19 windows) per `get_gas_transmittance` for 10 measurements and 2 viewing angles. The window
   subsets are already cached; the time is xarray overhead (~2000 small aligned operations per call, 57
   `get_gaseous_transmittance` calls with 19 windows), not arithmetic. Fix: compute all the windows of a term
   at once on the union of their channels (per-channel eta and s2), in numpy. Worth ~10 % of a matchup
   scene: done with task 8.
5. ~~**Open TODOs of `coxmunk.py`**~~ *Done:* the isotropic sigma2 is the total mean square slope, the wind
   direction turns counterclockwise as the viewing azimuth (tests); the wave shadowing now uses the
   azimuths relative to the wind.
6. ~~**Reproducibility of the scripts.**~~ *Done:* README of `scripts/sos_abs_coupling` (`sosabs` dependency, data
   `SOS_ABS_V3` ~0.7 GB, steps simulations → fit → notebook; whether the candidate CSV is tracked) and of
   `scripts/s2_toa_matchup` (L1C subsets, `aeronet_oc_db`, invRrs, outputs, `matchup_analysis.py`).
25. **Wavelength interpolation of the TOA LUT in log-log space** (as GRS 916399f and hGRS 6e290e6). The path
    reflectance, the diffuse transmittances and the spectral AOT are interpolated quadratically in linear space
    between the 10 nodes (`LUT.lut_preparation`, `Process`). Leave-one-out on the LUT: 1-10 % error at 400-800 nm
    and up to 60 % at 1000 nm, against 0.1-1.5 % in log-log. Validate with the OSOAA runs between the nodes that the
    LUT leaves out (0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 2.4 um, `scripts/wl_interpolation`), switch the scheme,
    update the regression reference, and recompute the matchup residuals at 443 and 865 nm (tasks 10, 24).
    *Done for the path reflectance* (branch `feature/wl_interpolation`): median error < 0.1 % for AOT <= 0.1
    (0.4 % at 900 nm, 0.6 % at 2400 nm) against -1 % at 450 and 850 nm and -4 to -9 % at 1150-1400 nm before; TOA
    reflectance of the template +1.3 % (+1.6e-3) at 443 nm, +0.9 % at 865 nm, +7.1 % at 1240 nm (merged in
    `develop`). *Matchups recomputed* (18 November 2026, header): +1.0 to +1.4 % at 443 nm, +0.13 to +0.20e-3 at
    865 nm. Remaining: at AOT 0.35 log-log overestimates by 1-2 % at 1150-1400 nm (interpolate the Rayleigh and
    aerosol parts separately?).
27. **Provenance of the Rrs reconstruction.** `reconstruction.py` uses the default sediment n_i shape of invRrs,
    which changed twice on 16 November 2026 (now `'atd_ext:0.5'`): record the invRrs version and settings in
    `provenance()`, set a minimum version, pin the shape in radcalnet_oc. *Urgent (22 November 2026)*: the
    released invRrs 1.4.0 still has `'wl_a_sed'`; `'atd_ext:0.5'` exists only in its unreleased branches, so the
    reconstructed Rrs (and the 1.2.0 products and matchups) depend on the branch installed. *Done (22 November
    2026)*: shape pinned (`reconstruction.NI_SHAPE`, fallback to the invRrs default with a warning), invRrs version
    and settings in the attributes `invrrs_*` of the reconstruction and of the products, `invRrs>=1.3`. Then: test
    the opt-in chlorophyll fluorescence of invRrs on the reconstruction near 685 nm (AERONET-OC has no band between 667 and
    865 nm; OLCI Oa10/Oa11 and MSI B5 are in the fluorescence peak).
23. ~~**Release 1.2.**~~ *Done* (1.2.0, 18 November 2026, tag `v1.2.0`). The `[Unreleased]` section had changed the default results (Rayleigh pressure scaling on by
    default: about -0.06 % of the TOA reflectance per hPa below 1015.2 hPa in the blue) and added the direct
    sunglint and its flags, the first uncertainty budget and the logging scheme: release them with a tag, so
    that the matchup and GRS/hGRS studies refer to a version, not to a branch.

## Tier 2: moderate (days to a week), mostly diagnostics on existing data

7. **ERA5 wind** in the input preparation of the sites where the station wind is missing (the `wind`
   input and the LUT interpolation are done).
8. **Matchup performance.** Profile one Sentinel-2 scene (about 15 s for ~10 measurements, 2.3 GB peak);
   cache what does not depend on the scene (LUT slices of the site, coupling windows) and simulate all the
   scenes of a site in one vectorised `Process` call over (time, geometry), with the memory capped per LUT
   node; robust parallel runs (worker timeouts, retries).
9. **Matchups at all AERONET-OC sites** with Sentinel-2 subsets (catalog of `aeronet_oc_db`), L1.5 and
   L2.0; per-unit gains (S2A, S2B, S2C) with bootstrap confidence intervals in `matchup_analysis.py`.
10. **Diagnose the NIR-SWIR deficit** on the existing matchups. *Mostly done (November 2026, validation
    report):*
    - ~~aerosols~~: the retrieved mixture is not the cause; the OPAC models consistent with the AERONET-OC AOT
      spectrum give too little SWIR path reflectance per unit AOT, also with a hygroscopic fine mode up to 95 %
      RH (`aerosol_diagnosis.py`); the AOT term is not significant once the glint angle and the cirrus band are
      in the regression (`aot_term_search.py`, `sixs_terms.py`);
    - ~~sunglint tail~~: heavy-tailed isotropic statistics fitted on the SWIR excess (`glint_tail_fit.py`,
      `glint_slope_inversion.py`); the wind term is in the core slope variance (retuned core
      0.003 + 0.0035 W with a tail fraction 0.10);
    - open: the remaining near-infrared term (about -1e-3 at 865 nm; the log-log interpolation adds only
      +0.13 to +0.20e-3, residual -2.5e-3 at AAOT L2.0, -1.8e-3 for AOT < 0.08, task 25); anisotropic statistics with the ERA5
      wind direction; refit of the glint statistics with the ERA5 wind instead of the platform wind (task 7)
      before changing the defaults of `Sunglint`; thin cirrus in the simulation or as a screening term;
    - open: screening (box size 600 m half-size vs 150-300 m, SWIR and cirrus thresholds, homogeneity). Adjacency:
      moved to task 33. The land term is not the common NIR excess: the excess is the same at the three sites, 13-29
      km from the coast. SMART-G with the CAMS aerosol profiles gives 0.28-0.42e-3 at VEIT at 865 nm at nadir
      and 0.41-0.69e-3 for the OLCI east views (land 0.30), and VEIT higher than CORO, unlike the matchups.
    - *Regression slope below 1 (22 November 2026, `scripts/s2_toa_matchup/slope_analysis.py`)*: the slope of the
      simulation against MSI is 0.65-0.71 at 865 nm and 0.27-0.52 at 1610-2190 nm (VEIT, CORO, ROI, sunglint-flag
      selections). With MSI on the x axis, 1 - slope = cov(MSI - sim, MSI) / var(MSI): a term missing from the
      simulation that grows with the signal; the noise of the ROI median (regression dilution) is < 0.001. The
      cirrus predicted from B10 is fully missing (regression coefficient 1.0-1.5) and explains 0.12-0.28 of the
      deficit (VEIT), the glint is not robust (sign changes with the selection). At 865 nm the deficit closes
      without cirrus and with |dt| < 15 min (slope 0.97, VEIT, 81 matchups): cirrus and the time mismatch. In the
      SWIR it does not (0.48 at 1610 nm, 0.42 at 2190 nm) and it grows with the AOT (2190 nm: 0.39 for AOT < 0.1,
      0.25 above 0.15). *Coarse mode ruled out (23 November 2026)*: the retrieved mixture is 97 % WASO (median);
      with the per-model path reflectances of `aerosol_diagnosis.py`, a maritime mixture brings the slope to 0.99 at
      1610 nm but with a +53 % bias, and the residual fitted on (MACL - retrieved) asks for only 8-18 % of MACL and
      moves the slope from 0.48 to 0.52. *Glint variability*: for the scenes without cirrus and |dt| < 15 min the
      slope is about 1 beyond 55 deg of glint angle in all the bands (865: 1.18, 1610: 1.20, 2190: 0.98; r 0.7-0.9)
      and collapses below 45 deg (0.15-0.34 in the SWIR) with a small mean residual: the simulated glint is right on
      average but does not follow the scene-to-scene variation of the real glint (station wind, mean slope
      statistics). A slope below 1 is then the share of the MSI variance that the simulation reproduces
      (x = s + m, b = var(s) / var(x)), not a term proportional to the signal. Next: compare this variance with
      u_glint (is the glint uncertainty large enough at 35-55 deg?), test the ERA5 or CAMS wind and the wind
      variability within the hour (tasks 7, 29), and repeat per glint-angle bin on the Sentinel-3 OLCI matchups
      (Oa17-Oa21, more scenes at CORO); in the statements, show the regression per glint-angle class.
    - *Near-infrared term, OLCI and MSI together (27 November 2026, `scripts/aerosol_phase`)*: the same additive
      excess is seen by both sensors at 865 nm: +1.6 to +2.4e-3 for OLCI (three sites, S3A and S3B; slope 1.02,
      intercept 1.9e-3) and +1.6 to +1.9e-3 for MSI (VEIT, CORO, ROI, heavy-tailed glint). It is nearly flat from 709
      to 885 nm. The two sensors are calibrated independently, so it is a model or input term. It comes from below or
      inside the water vapour: in-band / continuum, it is attenuated like the simulated signal (OLCI 940 nm 0.52
      against 0.45, 900 nm 0.82 against 0.78; MSI B9 0.56 against 0.38). This rules out a sensor offset, stray light
      or high cirrus as the main term. In OLCI it is not glint: it is largest beyond 70 deg of glint angle and for the
      scenes without glint flag. It grows with the AOT and the viewing zenith angle, decreases with the sun zenith
      angle (about 0 in winter, 2.7e-3 in summer), and has a backscatter signature: dR = c0 + dP(theta)
      tau865 / (4 mu_s mu_v) gives the same dP curve for both sensors, from about -0.04 at 90-130 deg to +0.03 at
      150-170 deg, also at a fixed sun zenith angle. *AERONET almucantar phase functions at AAOT* (4670 V3
      retrievals 2018-2026, Level 1.5 with the Level 2 flag; mixture refitted per retrieval, 95 % WASO_rh0): omega*P
      at 865 nm is 12-22 % above the OPAC mixture, +0.03 at 90-150 deg and +0.05 at 160-170 deg. No OPAC component
      closes it: humid WASO and the coarse models have less backscatter than WASO_rh0. The single-scattering
      prediction with the same-day difference explains about half of the VEIT excess: OLCI 1.3 of 2.4e-3 (slope
      0.59 +/- 0.08), MSI 0.9 of 2.3e-3 (slope 0.80 +/- 0.19). A control with the same tau / (mu_s mu_v) scaling but
      no angular shape has no skill (R2 0.003 against 0.05-0.075). About 1e-3 remains where the prediction is zero,
      partly above the water vapour (missing Rayleigh above the vapour, cirrus). Caveats: the almucantar measures up
      to 2 sza only (median 124 deg at AAOT), so the backscatter part is the extrapolation of the retrieval (over the
      measured range the difference falls to +0.02 at 90-120 deg and about 0 at 150-160 deg); the AERONET single
      scattering albedo is unreliable at low AOD (about 2 of the 13 %). Not related to the HYPERNETS irradiance deficit
      of aqua3cs (5-9 % below the simulation, multiplicative, growing with the sun zenith angle, while the direct beam
      of radcalnet_oc matches Beer-Lambert with the AERONET AOT within 0.15 % at 865 nm). Next: OSOAA runs of a few
      VEIT matchups with the AERONET size distribution and refractive index instead of OPAC; the principal-plane or
      hybrid scans for the backscatter; inversions at GABU and CORO; an aerosol model with AERONET-like backscatter
      (narrower fine mode) in the LUT, if confirmed.
11. **Aerosol retrieval by default** when the spectral AOT is available (`kernel.Aerosol` is used only when
    called explicitly). *Deprioritised:* task 10 found no gain from the mixture in the NIR-SWIR; keep it for the
    consistency with the AOT spectrum, and revisit with the aerosol term of the uncertainty budget (task 17).
12. **Refactor `Process.execute`**: separate the physics from the assembly of the output dataset, so that
    the coupled terms can be tested on their own.
13. **Limits of the TOA LUT**: viewing zenith angles stop at 48.9° (below the swath edges of OLCI and VIIRS):
    quantify the extrapolation; check whether the LUT is scalar or vector.
26. **EnMAP and PRISMA radiometric closure** with the current radcalnet_oc: rerun the closure of hGRS
    (`hgrs/validation/aeronet_oc/closure.py`, EnMAP L1C against radcalnet_oc at the AERONET-OC stations, written
    with linear Rrs interpolation, before the pressure scaling and the glint) with version 1.2, the invRrs
    reconstruction and the direct glint; per-band gains with uncertainties; extend to PRISMA. It tells whether the
    VNIR/SWIR offset that hGRS corrects empirically (29c54ea), still seen in the red by the shallowat ACTIUM study,
    is a sensor effect.
    *O2-A conflict (21 November 2026), open.* The direct transmittance (SOS-ABS CKD, PRISMA glint scene) favours
    line-by-line O2, while the EnMAP closure on dark water (diffuse-path dominated) has lbl + path-length coupling
    +0.109 ± 0.023 too shallow in the 763.7 nm band (positive in 60/60 matchups, 9 sites, no smile or column
    dependence) and REPTRAN + coupling within 3 %. Ruled out: the aerosol scale height and model (ha1/ha4/ARCT
    variants, f_path changes ≤ 0.025 against the -0.07 needed), polarisation (-0.005), the radcalnet_oc chain and
    the way hGRS applies f_path (closure numbers come from `Process`), the EnMAP SRF position and width (±1 nm moves
    the error by ≤ 0.03). *Line-resolved SOS-ABS reference, done*
    (`scripts/sos_abs_coupling/o2a_lbl_reference.py`, output in `/data/sos_abs_coupling/v4_o2a/lbl_ref`):
    monochromatic runs through single-term CKD files (HITRAN 2012 Voigt, wings cut at 50 half-widths; 4 stratified
    sample sets of one wavenumber per 1 cm-1 interval, 259 wavelengths, v4 nominal settings). The ppld table
    applied per line under-predicts the line-resolved f_path by 0.038 (median, EnMAP band) and the CKD 1 cm-1
    f_path by 0.030: the CKD of SOS-ABS holds for the scattered light, and the real coupling is slightly stronger,
    the opposite sign to the EnMAP gap. Absorption in the RT is ruled out. Left: the EnMAP O2-A SRF shape or
    out-of-band response, the simulation inputs (surface pressure, water vapour term in the band), spherical
    geometry (small). *Low aerosol layer, done* (`scripts/sos_abs_coupling/o2a_variants_fpath.py`, variant ha05):
    scale height 0.5 km lowers the EnMAP f_path by only 0.009 (AOT 0.05) to 0.019 (AOT 0.2), from 1.21/1.14 to
    1.20/1.12, against a drop to about 1.0 needed. The hGRS gain analysis (error proportional to the signal,
    dR = 0.23 R; 756 and 771 nm bands consistent with every model; no air-mass, glint or AOT dependence) points to
    the EnMAP 763.7 nm band reading about 16 % low; to confirm with a closure over a bright land RadCalNet site,
    where the coupling hardly matters. *Land test, done (hGRS, 21 November 2026)*: 21 EnMAP L1C scenes over bright
    bare land (Bahia Blanca, Lampedusa, Senegal, Actium; R778 > 0.15, NDVI < 0.12), band depth against the linear
    continuum 749/778 divided by the two-way direct lbl O2 transmittance at the scene air mass. The 756 and 771 nm
    bands agree within ±2.5 %; the 763.7 nm band reads 0.917 (0.873-1.009, processor V010502, 14 scenes, the version
    of all the water matchups) and 0.947 (V010506, 7 scenes), with no significant air-mass slope. The coupling over
    a bright surface hardly changes the prediction: SOS v4 nominal, f of the total TOA signal 1.004-1.010 for
    albedo 0.2-0.3 (surface share 88-96 % of the band signal), against 1.13-1.21 at albedo 0. The EnMAP band
    deficit is therefore about 9 % (V010502), half of the water gap. With the water matchups corrected by the land
    deficit (per air mass), EnMAP / simulation is 0.92 for lbl + path-length coupling, 1.03 for lbl decoupled and
    1.05 for REPTRAN + coupling: the water data behave as f_path ≈ 1.03-1.05 against 1.12-1.20 from SOS, and the
    earlier agreement of REPTRAN + coupling came from the band deficit compensating its over-absorption. No
    surface-like term (water-leaving, glint residual, adjacency, f ≈ 1.0) can explain the remaining 8 %: it would
    need a share of about 0.8 of the band signal over dark water. *Brightness bins, done (hGRS)*: bare pixels of
    the 21 scenes binned by R778 from 0.06 to 0.41: the uncorrected 763.7 nm ratio is flat (0.89-0.93 over a factor
    of 7 in signal; within-scene slope of ln g against ln R778 +0.010, interquartile -0.03/+0.05), 756 and 771 nm
    within 1.6 % in every bin. Non-linearity or out-of-band response of the band are not supported, although the
    water matchups (R778 about 0.03) lie a factor of 2 below the darkest land bin. Status: band deficit about 9 %
    (V010502), independent of the signal level; about 8 % left over water with lbl + coupling (apparent f_path
    1.03-1.05 against 1.12-1.20 from SOS-ABS), unexplained (write-up in hGRS,
    docs/source/tutorials/research/o2a_enmap_closure.rst). This decides the O2-A default (lbl or REPTRAN) in radcalnet_oc and hGRS; neither is
    supported by the corrected water data yet. *Sentinel-3 FLEX mode, same sign (21 December 2026; S3FLEX_ACaqua
    notebook `atbd_v1.1_figures.ipynb`, commit 50c4c1d; numbers corrected 22 December 2026, commit b35f9ac, after the
    TOA reflectance of the stacked FLEX-mode product was found 22-27 % too low, pi L / F0 without 1/mu0)*: on the
    coccolithophore bloom pixel of the FLEX ATBD (OLCI FLEX-mode bands of 1.72 nm FWHM, aot(550) 0.073 from the
    black NIR, L2A 0.089, air mass 2.42), lbl + path-length coupling leaves Rrs at -1.7e-3 sr-1 in the 761 nm band
    (dark water: the atmosphere simulated too bright in the band; 1.1 sigma below zero with the coupling uncertainty).
    Band position (detector lambda0, ±0.1 nm), width (×0.9), pressure (+10 hPa) and the full-range table change it by
    less than 4e-4; a share of 0.28 of the direct-beam transmittance in the path reflectance makes Rrs smooth
    through the band (O2-A rms 5.4 -> 2.1e-4 sr-1; f_path 1.63 at 761 nm). The line-resolved SOS-ABS set above,
    integrated over the FLEX-mode bands (sza 45°, vza 20-36°, glint angle > 30°), gives f_path 2.05 ± 0.03 at 761 nm
    against 1.87 for gasabs (aot 0.05; 1.76 against 1.65 at aot 0.2), higher in every absorbing band: the coupling of
    gasabs is slightly too absorbing, and the share goes the other way, as the EnMAP water data. Two sensors, bands
    of 1.7 and 8.8 nm, dark water darker than the RT in the deep O2-A band: a common cause is likely (spectral
    responses, radiometry of the deep bands). Also: the ppld table is fitted for aot(550) >= 0.05, and f_path
    increases as the aot decreases, so pixels of lower aot are clipped to a coupling that is too absorbing. *Direct-beam O2 on the same
    profile, done (21 December 2026, same notebook, commit 94ab042)*: gasabs (`o2_lbl_tau.nc`) and the line-resolved set both use the
    AFGL midlatitude summer profile at 1013 hPa (O2 column 4.51e24 molec cm-2). At the wavenumbers sampled by SOS-ABS,
    SOS-ABS matches a Beer-Lambert integration of the HITRAN 2012 lines of the reference on the AFGL layers of
    gasabs within 0.3 % (vertical optical thickness -0.4 %): the RT and its layering are fine. The gasabs table is
    2.1 % more opaque than HITRAN 2012 (median), band transmittance -2.2 % at 761 nm (FLEX-mode band, air mass 2.42):
    the line data of HAPI, whose HITRAN edition the table does not record (to add). The earlier 0.217 against 0.230
    came mostly from the sampling of one wavenumber per 1 cm-1 (+3 % on the band transmittance at 761 nm). The
    direct-beam O2 is ruled out: gasabs already absorbs 2 % more, the helpful sign, against the 13 % needed by the
    FLEX pixel in the path reflectance. Plan for the FLEX data (aerosols from the Sentinel-3 tandem, pressure fixed,
    O2 bands for per-scene self-calibration): Claude Doc "FLEX atmospheric correction over water: retrieval plan".
24. **Blue bias and pressure.** With the Rayleigh pressure scaling (done, validated with OSOAA), the residual at
    443 nm should decrease by about 0.64 % per % of pressure, but the matchups give -0.11 (t = -0.6), about three
    standard errors away: another blue term correlated with the pressure is likely present (Rrs used at nadir,
    task 15; clear and calm days at high pressure). Investigate before using the blue bias of the matchups.
    Close the real-scene check of the scaling in GRS (223 Sentinel-2 images) and hGRS (103 EnMAP matchups)
    against AERONET-OC (`scripts/rayleigh_pressure`; runs in progress).
    *Rerun with the pressure scaling and the log-log interpolation* (18 November 2026, header): the median residual at
    443 nm goes from -3.0 to -1.8 % (AAOT L2.0); the pressure part is small (-0.09 to +0.33 % of the TOA
    reflectance). The bias is now concentrated at low AOT: -2.8 % (AAOT L2.0) and -2.6 % (Galata) for AOT < 0.08,
    -0.1 and +0.1 % for 0.15-0.3. Next: regress the new residual on the pressure, AOT and Rrs(443) to separate a
    Rayleigh / surface term from an aerosol compensation (the aerosol retrieval or the fine-mode share may hide
    the deficit at higher AOT).

28. **Shared physics across radcalnet_oc, GRS and hGRS.** The path-length coupling, the Rayleigh pressure
    scaling and the log-log interpolation are implemented three times: a set of reference values (inputs and
    expected outputs) tested in the CI of each package, so that they do not drift apart (e.g. the reference
    pressure 1013.2 hPa of the linear scaling of GRS against 1015.2 hPa of the LUT runs). Since 21 November 2026
    the heavy-tailed glint statistics (`cm_iso_t`, `cm_iso_mix`) are also in the `coxmunk` package, and AQUA3CS
    has its own surface-to-TOA simulation: include the glint statistics in the shared references, and make AQUA3CS
    call radcalnet_oc (or check it against it) rather than keep a third TOA model.
29. **One wind source for the glint.** Refit the heavy-tailed glint statistics with the ERA5 or CAMS wind (GRS
    uses CAMS) before changing the defaults of `Sunglint` (with task 7); then test the glint-fraction flags of
    radcalnet_oc as the glint screening of GRS (hook: its new `p_slope` switch). Since 20 December 2026 the wind
    also sets the whitecaps (task 34): the coverage grows as U^3.52, so 10 % of wind is about 40 % of foam;
    compare the station and ERA5 winds of the matchups for both terms.

30. **RadCalNet site documents.** VEIT-U (revision 3) and CORO-U (revision 1) are on 1.2.0; bring GABU-U to the
    same state (products, budget with the model gap, Sentinel-2 matchups in a region of interest; Galata has no
    fixed-structure detection yet), revise the Q documents, link CORO-U to Overleaf, and update the statements when
    the products change (tasks 14, 27). *22 November 2026*: CORO-U and CORO-Q linked to Overleaf (CORO-Q first
    draft from GABU-Q, AERONET-OC climatology by `site_climatology.py`); Sentinel-2 overview and zoom in the Q
    documents (`site_rgb.py`, GABU added, no ROI at Galata yet). *Data issue*: at Section-7 the AERONET-OC wind
    is one constant value per month from April to August 2026 (level 1.5; also runs of constant wind and pressure in
    March 2021, level 2.0): fill or climatology values, which feed the sunglint and its uncertainty in the CORO
    products of these months; flag or replace them (ERA5 wind, task 7) before the next CORO products.
    *Delivered (4 December 2026)*: the six documents (VEIT, GABU, CORO; Q and U) are harmonised on the layout of
    VEIT-Q, all at revision 2 (2026/12/04; each log has revision 1 and revision 2), RadCalNet logo on
    the U title pages, pushed to Overleaf; PDFs named QA4EO-WGCV-RadCalNet-<code>-<Q|U>-v1. Content added:
    - *GABU-U on 1.2.0*: region of interest at Galata (square of half-size 200 m minus the platform + 100 m,
      `roi_selection.py`, `s2_toa_matchup.py`), Sentinel-2 matchups rerun with v1.2.0, regression slope (1.01 at
      665 nm, 0.70 at 865 nm, 0.32 at 1610 nm), uncertainty per sunglint level (median / p90 at 865 nm: 12.3 / 34.9 %
      all geometries, 9.6 / 21.7 % without high or near-specular, 9.3 / 13.8 % without moderate either).
    - *Q documents*: Sentinel-2 image and platform location instead of Google Earth (`site_rgb.py`); spatial
      uniformity (relative IQR at 865 nm, 5-7 % from 200 m to 3 km); products Rrs per site; compact AERONET-OC
      climatology (`site_climatology.py`: AOT(500) and Angstrom exponent from the valid bands nearest to each
      wavelength, Galata bands changed in 2018).
    - *300 m (OLCI) pixels* (`s3_pixel_contamination.py`, Sentinel-2 L1C aggregated over 25 grid offsets): the pixel
      containing the platform is +0.24 / +0.30 / +0.64e-3 above the far field at 865 nm (VEIT / GABU / CORO, +1.3 /
      +1.7 / +3.8 %, p90 up to 8 %), but the 3x3 median of the matchups only +0.02 to +0.05e-3 (0.1-0.3 %), and
      0 without the platform blocks: the 3x3 median is adequate for OLCI.
    Remaining: update the statements when the products change (tasks 14, 27, 32); the Section-7 wind issue above.
31. **Sentinel-3 OLCI Cal/Val monitoring** (`notebook/sentinel3/sentinel3_radcalnet_oc_toa_calval_monitoring.ipynb`):
    ratio OLCI / simulation per band, site and platform at VEIT, GABU and CORO with the 1.2 model, the uncertainty
    budget and the glint flags. Quick run (VEIT, summer 2020): OLCI 1-2.5 % above the simulation in the blue,
    within u_sim; S3A - S3B +1.2 to +1.9 % (not significant); O2-A (Oa13) and Oa14 still too shallow.
    *Full run done (22 November 2026)*: 2027 matchups from April 2016 to August 2026 (VEIT 830, CORO 624, GABU 573),
    1735 without high or near-specular glint (`/data/radcalnet/matchups/sentinel3/v1.2.0`). Statement figures and
    tables (`scripts/radcalnet_products/s3_statement_figures.py`) are in VEIT-U and CORO-U (media v1.3). Tutorial
    rerun with 1.2.0 (27 November 2026). Findings:
    - *Visible*: OLCI is above the simulation by +1 to +3 % at 400-560 nm, within u_sim (1.1-4.2 %).
    - *S3A - S3B*: significant over the archive, +1.2 to +2.5 % in the visible (90 % bootstrap interval excludes 0;
      Oa03 +2.2 % at VEIT, +2.1 % at CORO), smaller and not significant beyond 750 nm. This is a sensor term, and it
      is consistent between the sites.
    - *Near infrared*: an additive excess of +1.6 to +2.4e-3 at 865 nm (ratio +10 to +13 % at Oa17, +26 to +33 % at
      Oa21), the same as MSI. It grows with the viewing zenith angle, the AOT and toward backscattering, and is not
      glint (task 10, `scripts/aerosol_phase`). Oa21 has a larger excess than Oa17 (3.0-3.8e-3), probably specific
      to OLCI.
    - *Absorption bands*: Oa13 is 5-8 % below the simulation (OLCI deeper than simulated), beyond the NIR excess
      (task 26). Oa19 and Oa20 are absorbed like the surface signal.
    - *Drift* (Theil-Sen, 90 % interval): none at CORO and GABU (|drift| < 0.6 %/yr, intervals include 0). At VEIT,
      S3A drifts by +0.1 %/yr at 443 nm, +0.3 at 665 nm, +0.7 at 865 nm and +1.4 at 1020 nm (all significant), and
      S3B by +0.15 %/yr at 443 nm. *Checked (27 November 2026)*, VEIT, scenes without high or near-specular glint:
      - 865 nm: mostly sampling. 2017 has no July-September scene (46 % January-March), when the NIR excess is
        smallest, and 2017-2018 give the lowest ratios (+4.7 and +8.2 %, against +10 to +17 % from 2019). With month
        terms the S3A drift falls from +0.68 +/- 0.31 to +0.45 +/- 0.31 %/yr (+0.44 with the VZA, SZA, scattering
        angle and tau865 / (mu_s mu_v) as well); from 2019 it is +0.26 [-0.22, +0.76] %/yr. Not significant.
      - 1020 nm: a drift remains, +1.1 +/- 0.5 %/yr for S3A after the month and geometry terms, +1.3 [+0.5, +2.2]
        (S3A) and +1.4 [+0.3, +2.6] %/yr (S3B) from 2019, about 0.1e-3 of reflectance per year. It is seen on both
        platforms but not at CORO or GABU, so it is not a sensor drift.
      - 443 nm: +0.1 +/- 0.06 (S3A) and +0.19 +/- 0.09 %/yr (S3B), +0.22 [+0.09, +0.36] %/yr for S3B from 2019; about
        0 at CORO and GABU. Small, VEIT only.
      - Not the tower: the box with and without the centre pixel gives the same drift (difference < 0.03 %/yr). Not
        the AERONET-OC inputs: no trend of the AOT(550) or the Angstrom exponent at VEIT (S3A: -0.001 +/- 0.002/yr,
        -0.008 +/- 0.009/yr), level 2.0 throughout. The OLCI and simulated reflectances have no significant trend on
        their own (Oa21 S3A +0.07 +/- 0.17 and -0.06 +/- 0.13e-3/yr): the 1020 nm drift is a small difference of the
        two, within the noise of each.
      - *AERONET-OC stations (27 November 2026)*: the VEIT simulations merge two SeaPRISMs of the tower, `Venise`
        (alone until 2017-10, legacy instruments 62, 76, 176, 178, 236, 703) and `AAOT` (from 2017-10, instruments 1001
        and 1011 alternating about yearly; alone from 2023-03). The 1020 nm residual (month and geometry removed)
        depends on the mix: S3A -5.5 % with Venise only, -2.4 % with both, -0.3 % with AAOT only (S3B -8.1, -4.2,
        -2.3 %). Concurrent measurements (2470 pairs within 10 min, 2017-10 to 2023-03) agree within 1-2.5 % in AOT
        and 1-2 % in Rrs at 440-667 nm, but the Venise Rrs is higher in the near infrared: 9.0e-5 against 4.9e-5 sr-1
        at 870 nm and 2.4e-5 against 0.1e-5 sr-1 at 1020 nm (median), up to 1e-4 in 2018 and 7e-4 at 1020 nm in 2023.
        The reconstruction fits these bands, so the Venise records raise the simulated Oa21 (pi Rrs T of 1e-4 is
        about 0.3e-3, 2.5 % of the TOA signal). The shift from Venise to AAOT over the archive makes the apparent
        drift. With the AAOT-only matchups no band drifts: 443 nm +0.05 +/- 0.10 (S3A) and +0.07 +/- 0.13 %/yr (S3B),
        865 nm +0.30 +/- 0.50 and -0.57 +/- 0.68, 1020 nm +0.80 +/- 0.73 and -0.48 +/- 0.96 %/yr. The AAOT
        instruments 1001 and 1011 differ by about 0.2-0.75 % at 443 nm (S3A, S3B), within the noise.
      Status: the VEIT drift is explained by the sampling (865 nm) and the change of AERONET-OC station (1020 and
      443 nm). Next: use AAOT only for VEIT where both stations exist (and drop the Venise bands at 870 and 1020 nm
      from the reconstruction before 2017-10), rerun the VEIT OLCI monitoring, and report the drift deseasonalised in
      the statements. The Sentinel-2 matchups and the RadCalNet products of VEIT use AAOT only and are not affected.
      - *Rerun with AAOT only (28 November 2026)*: VEIT simulated from the AAOT station only (level 2.0; notebook cell
        4, the simulation cache now keyed on the stations), 764 matchups 2017-10 to 2025-07, 384 S3A and 294 S3B
        without high or near-specular glint (was 435 and 302). The median ratios hardly change (443 nm 1.030 / 1.009,
        865 nm 1.125 / 1.105, 1020 nm 1.328 / 1.291). The 1020 nm residual of the scenes when both stations existed is
        still -2.5 % (S3A; S3B -4.5 %) against -0.8 % (-2.9 %) when only AAOT did, with the same AAOT inputs: the
        Venise records explained the Venise-only years (2016-2017), not that step, which is a period effect (S3A yearly
        residual -10.5 % in 2018, -1 to +4 % from 2020; year-to-year scatter about +/-4 %, RSD 17 %). Drift with month
        and geometry terms (veit_station_mix.py drift): 1020 nm S3A +1.52 +/- 0.57, S3B +0.22 +/- 0.71 %/yr; 865 nm
        +0.71 +/- 0.38 and -0.11 +/- 0.49; 443 nm +0.17 +/- 0.07 and +0.20 +/- 0.09 %/yr. The AAOT instruments 1001
        and 1011 agree at 1020 nm (S3A -1.1 and -1.2 %). The plain Theil-Sen drift of the monitoring csv and of the
        VEIT-U table is larger (S3A 443 nm +0.18, 1020 nm +1.56 %/yr) because it keeps the seasonal sampling.
        VEIT-U v1.3 S3 figures, table and numbers of section 4 regenerated (local, not pushed to Overleaf).
      Status: Venise removed from VEIT. The 1020 nm drift is reduced to one platform (S3A) and driven by 2018; the
      443 nm drift of about +0.2 %/yr on both platforms remains at 2-2.5 sigma. Next: the S3A 2018 scenes at 1020 nm
      (processing baseline, aerosol inputs), and the deseasonalised drift in the statements.
      - *S3A 2018 at VEIT (28 November 2026)*: the S3A drift is 2018 only. Without 2018: 1020 nm +0.67 +/- 0.74,
        865 nm +0.16 +/- 0.48, 443 nm +0.05 +/- 0.09 %/yr (S3B 443 nm +0.20 +/- 0.10 with or without 2018). The
        2018 scenes (53) are low in all bands together (worst scenes -38 / -26 / -11 % at 1020 / 865 / 443 nm, AOT
        0.37), in summer and winter, Jan-Apr and May-Dec alike. Ruled out:
        - processing: all products are the 2024 reprocessing (baseline 004, MAR) up to 2024;
        - the S3A sensor: in the tandem phase (5 VEIT and 3 GABU pairs within 5 min, June-October 2018) S3A reads
          +2.4 % above S3B at 1020 nm (+1.4 % at 443 nm) on the same scenes, the simulations agree within 0.3 %; GABU
          S3A is normal in 2018 (-1.8 %);
        - the water: the AAOT Rrs(1020) is -1e-5 to +1e-5 sr-1 every year;
        - the AOT calibration: AAOT and Venise agree in the second half of 2018 (870 nm +0.0005, 1020 nm -0.009,
          687 pairs); AAOT is +0.015 (+24 %) above Venise at 870 nm in January-June 2018 (169 pairs, instrument 1001),
          which can explain part of the first half only;
        - the AOT level alone: 2018 has more turbid scenes (median AOT550 0.164 against 0.116), but at the same AOT
          the S3A 2018 residual is still 8-14 % lower at 1020 nm (4-9 % at 865 nm) for AOT > 0.08, and a 2018 term
          after the inputs (AOT, Angstrom, TCWV, chl, wind, glint angle) is -9.8 +/- 3.4 %.
        In all years the ratio falls with the AOT (1020 nm S3A +4 % at AOT < 0.08 to -8 % above 0.25, S3B -1 to
        -15 %): the additive NIR excess of task 10 expressed as a ratio, not a new term. S3B has only 14 scenes in
        2018, so a platform effect cannot be separated from a 2018 VEIT input effect.
      Status: open, VEIT 2018 only. The statement drift should be quoted from 2019 (S3A 1020 nm +0.49 +/- 0.75,
      443 nm +0.01 +/- 0.09 %/yr; S3B 443 nm +0.20 +/- 0.10) or with 2018 flagged.
    Next: the S3B spectral responses (the S3A response shifted to the detector lambda0 is used for both
    platforms), an OLCI model gap (task 17; u_model is derived at VZA < 12 deg and the NIR excess grows with the
    VZA), the S3A 2018 scenes at VEIT (1020 nm), and the per-band gains with the uncertainty budget.
32. **Rrs reconstruction error at 620 nm.** Leave-one-band-out test of the invRrs reconstruction (tutorial
    `radcalnet_oc_invrrs_reconstruction`, invRrs 1.6.0.dev0, default settings, 3 December 2026): the 620 nm band,
    predicted from the other bands, is overestimated by 15 % at AAOT (April 2025, 196 spectra; median 3.7e-4 sr-1)
    and 27 % at Galata (July 2023, 170 spectra; 2.9e-4 sr-1), positive in nearly all spectra; it is already +6 %
    (AAOT) and +15 % (Galata) when fitted. The model shape between the green maximum and the chlorophyll
    absorption at 667 nm is too high. Same test: 560 nm -10 % at AAOT, 443 nm -7 % at Galata, 779 and 865 nm +27 to
    +50 % at AAOT (2-5e-5 sr-1, already in the unweighted fit). At TOA, 3e-4 sr-1 is 0.8-0.9e-3 in reflectance
    (pi Rrs times the transmittance), 1-2 % at 620 nm; it falls in OLCI Oa6-Oa7 (560-620 nm) and between MSI B3
    and B4, whereas the uncertainty budget (task 17) takes 5 % of Rrs at all wavelengths.
    Next: find the term of the model that makes the excess (phytoplankton absorption of Ciotti S_f = 0.3 near
    600-640 nm, slope of the dissolved and detrital absorption, sediment n_i shape; weighting `sigma`); check it on
    hyperspectral Rrs (HYPERNETS at VEIT, task 18) and on other sites and seasons; look for a 620 nm signature in
    the OLCI Oa7 ratios (task 31); add a band-dependent reconstruction term to the uncertainty budget (task 17)
    from the leave-one-band-out errors; report it to invRrs if the model shape is the cause.
    *Sentinel-3 FLEX mode, 601-621 nm (22 December 2026; S3FLEX_ACaqua notebook `atbd_v1.1_figures.ipynb`, commit
    b35f9ac)*: with the corrected TOA reflectance (see task 26: the stacked FLEX-mode product lacks 1/mu0), the best
    invRrs fit of the coccolithophore bloom pixel (14 HABLAB species, 5 water parameters, RMSD 3.1 %) stays 2.4-2.6
    sigma above the retrieved Rrs at 601, 616 and 621 nm, the sign of this task. A test independent of the aerosols,
    the glint and smooth offsets of the correction (notch of the mean of the three bands below the 586-697 nm line,
    against the red slope Rrs(586) - Rrs(697), compared with invRrs simulations of the same slope) shows no
    band-level error: 80 clear-water pixels of the scene follow the simulations (median excess -0.3e-4 sr-1, IQR
    -0.9 to +0.7e-4), as 80 pixels of another acquisition (30 July 2018, western Mediterranean, read from the
    FX1-FX3 products: +1.2e-4); the bloom pixel is within the simulated range. The deficit of 3.5e-4 sr-1 found first
    (commit 20c65e4, ROADMAP ed8d17d) was an artefact of the missing 1/mu0, which leaves in Rrs a fraction of the
    spectral features of the TOA signal (ozone Chappuis band, water absorption at 600 nm). The bloom residual at
    601-621 nm thus adds to the evidence of an invRrs excess near 620 nm.
34. ~~**Whitecaps.**~~ *Done* (20 December 2026, release 1.4.0). `Process.compute_whitecaps` (or
    `execute(whitecaps='dierssen2019')`): coverage 2.95e-6 U^3.52 (Monahan and O'Muircheartaigh 1980) times the
    foam reflectance of `coxmunk.foam` (coxmunk 1.11.0: 0.22 in the visible, Koepke 1984, times the spectral factor
    of Dierssen 2019, polynomial in the water absorption; Eq. 7 of the paper has a sign typo), a Lambertian term
    attenuated as the water-leaving term; `Rwhitecaps` (not in `Rtoa`), `Rwhitecaps_unc` (100 %: scatter of the
    coverage, Gordon and Wang 1994) and `u_whitecaps` in the budget. `residual_budget.py` takes the same spectral
    factor (B11 0.13 and B12 0.064, were 0.15 and 0.10). Rerun on the v1.2.0 and v1.3.2 matchups
    (`/data/radcalnet/studies/residual_budget/foam_2026-12-20`): the residual moves by at most 0.11e-3 (B12), the
    closure fractions do not change, the model gap table by at most 0.09e-3 (not reshipped): the winds of VEIT and
    CORO are low (median 2.7 and 4.7 m/s, max 11). Open: the coverage formula (Callaghan et al. 2008 and
    Salisbury et al. 2013 give less foam at moderate wind than Monahan; a choice in `coxmunk.wind`, compared in the
    coxmunk notebook, would also ground the 100 %); the wind source (task 29); the whitecaps in the Cal/Val
    products (`products.py`, `make_products.py`: a change of the product format, for a product release).

## Tier 3: substantial (weeks)

14. **Path-length coupling beyond 990 nm.** Adopt the windows of the candidate table
    (`scripts/sos_abs_coupling/gas_coupling_ppld_full.csv`) where the gain is large and survives
    cross-validation: H2O 1000, 1130, 1380, 1880, 2150 and 2450 nm, O2 1270 nm, CO2 2010 nm; keep O3-VIS and
    CO2 1600 nm decoupled (eta close to 1). CH4: the package couples only H2O and the background gases
    (`GaseousTransmittance.COUPLED_GASES`) while the CH4 1660 and 2300 nm coefficients were fitted on the
    total transmittance: add CH4 to the coupled gases or drop these windows. Validate end to end before
    changing the default: band path reflectance against the coupled SOS-ABS simulations (first H2O 1380 and
    1880 nm, where the absorption tables differ by 30-40 %), then against MSI B10 (simulated ~1e-7 vs
    8e-4 observed). *End-to-end check done* (`scripts/sos_abs_coupling/check_fullrange_s2.py`, 20 November 2026):
    B10 0.20e-3 with the candidate table against 0.50e-3 observed (correlation 0.73), other bands unchanged; the
    1380 nm model, fitted on the wings, recovers 40 % of the core. SOS-ABS set v5 of the saturated cores
    (`/data/sos_abs_coupling/v5`, 88 CKD intervals of 1344-1471 and 1801-1964 nm) done: refit the 1380 and 1880 nm
    windows on v3 + v5. The residual budget assigns the B10 floor of 0.5e-3 to Rayleigh scattering above the water
    vapour (55 +/- 8 % of the molecules in single scattering), which the coupled transmittance of the whole path
    removes: add it as a term above the absorber before changing the default. *Cores refitted (22 November 2026,
    `fullrange_v5.py`, table `gas_coupling_ppld_full_v5.csv`)*: windows H2O-1380 and H2O-1880 fitted on v3 + v5
    (154 + 88 channels): bias of T_atm in the cores -0.034 -> -0.011 (1380) and -0.025 -> -0.005 (1880), wings
    unchanged; MSI B10 dark-water path reflectance 0.92 of SOS-ABS (0.85 with the v3 fit, 0.15 decoupled), e.g.
    1.16e-3 (SOS) against 0.92e-3 at AOT 0.05 and 0.5 g cm-2. Next: rerun `check_fullrange_s2.py` with this table
    (the end-to-end B10 was 0.20e-3 with the v3 fit, against 0.50e-3 observed: the gap is larger than the 15 % of
    the fit, so look at the band integration and the H2O table of the package in the cores).
    *End-to-end check with the v5 table (27 November 2026, `check_fullrange_s2.py --table
    gas_coupling_ppld_full_v5.csv`, same 59 VEIT L2.0 matchups as the v3 run; outputs in
    `/data/radcalnet/studies/fullrange_check`)*: B10 without cirrus (N 30) is 0.26e-3 with v5 against 0.20e-3 with
    v3 (median, +29 %), 0.50e-3 observed and 0.55e-3 for the single-scattering Rayleigh above the water vapour; the
    correlation with the L1C stays 0.74. The v5 simulation reaches 0.51 of the observation (0.60 below 15 kg m-2 of
    water vapour, 0.49 above), against 0.92 of SOS-ABS in the table check of `fullrange_v5.py` (dark water, AOT 0.05,
    0.5 g cm-2). The other bands do not change (B11 by 1e-6). The refit of the cores is not the limiting term: the
    end-to-end B10 is still half of the observation, so the gap is in the chain between the table and the band (band
    integration of the saturated core, H2O absorption table of the package against SOS-ABS, wetter atmospheres than
    the table check) or in the missing Rayleigh above the water vapour itself. Next: B10 of the package against
    SOS-ABS at the matchup water vapour (2-3 g cm-2), then the Rayleigh-above term.
    *SOS-ABS at the matchup water vapour (28 November 2026; corrects the two entries above).* The B10 values of
    SOS-ABS in `fullrange_v5.py` were wrong beyond 0.5 g cm-2: in `coupling.effective` the direct glint removed
    from the absorbing path, G Tg_dir(m), is interpolated in log space, and Tg_dir = 0 in the saturated cores of the
    v5 set gave nan in R0_abs and Tatm for 60 % of its samples (85 of 88 wavelengths; v2, the set of the package
    table, 0 %; v3 0.05 %, 2 wavelengths). The band integral filled them with 0. Fixed (glint term 0 where Tg_dir =
    0). Corrected SOS-ABS B10 of dark water, median over the geometries: 1.43 / 1.00 / 0.87e-3 at 0.5 / 2 / 4 g cm-2
    (AOT 0.05), 2.33 / 1.47 / 1.16e-3 (AOT 0.15), against 0.92 / 0.12 / 0.07e-3 and 2.02 / 0.28 / 0.14e-3 for the
    PPLD v3 + v5 model: the model is 0.19 of SOS-ABS overall (not 0.92). The fitted table does not change (same
    coefficients, byte-identical file): the fit works on the effective air mass, which has no value where
    Tg_dir = 0, so the saturated cores never entered it, with or without the bug. *Gas profiles*
    (`b10_profiles.py`, SOS-ABS, six standard profiles, 1-3 g cm-2, MSI B10 response of the L1C, sza 40 deg,
    vza < 12 deg): mid-latitude summer 0.69e-3 at 2 g cm-2 (AOT 0.05), 0.94e-3 (AOT 0.15); the profiles stay within
    about +/-10 % (subarctic winter 0.61, tropical 0.75e-3). *L1C*: the floor is real signal (B10 quantised at 1e-4,
    pixels down to 1-3 DN but almost never there, no dependence on the processing baseline 04.00-05.12 or the
    year; 5th percentile 0.47-0.50e-3 above 25 kg m-2 over all the 325 scenes). Status: SOS-ABS (0.7-0.9e-3 at the
    matchup AOT and water vapour) is at or above the L1C (0.50e-3), the package is at 0.26e-3. The shortfall is the
    form of the photon path-length model, which cannot represent the scattering above a saturated absorber, not the
    profile or a missing physical term. The single-scattering Rayleigh-above estimate (0.55e-3) is not a reference
    either; the clear-scene selection of `check_fullrange_s2.py` (excess over it < 1e-4) is circular. Next: an
    explicit term for the path reflectance above the absorber in the saturated windows (Tatm floor from SOS-ABS,
    function of the AOT, water vapour and geometry), validated against SOS-ABS, then the L1C; the remaining
    SOS-ABS - L1C difference (about 1.5x) points to the aerosol vertical profile (scale height 2 km in the sets).
15. **Bidirectional Rrs.** Adapt the normalised AERONET-OC Rrs to the viewing and solar geometry of the
    satellite (f/Q tables, or the invRrs reconstruction at the satellite geometry instead of nadir); possibly
    part of the -3 to -4 % at 443 nm. Use the per-band viewing angles of MSI.
16. ~~**Direct sunglint in the package**~~ *Done* (`Process.compute_sunglint`, `Process.execute(sunglint=...)`):
    TOA direct glint with the gaseous and direct transmittances of the Sun-surface-sensor path, glint angle,
    bitmask of glint levels and near-specular geometry (`GLINT_FLAGS`) replacing the fixed 30° glint angle
    (Youden index 53 vs 51 on the 715 matchups), uncertainty from an ensemble of slope statistics and wind
    +/- 1.5 m s-1, spectral flag `glint_uncertain`. Remaining: gaseous transmittance of the glint path consistent
    with the coupling; anisotropic statistics (task 10).
17. **Uncertainty budget per band.** *First version done* (`radcalnet_oc.uncertainty.uncertainty_budget`: AOT,
    water vapour, O3, pressure, wind and Rrs propagated through `Process` by central differences, glint term,
    quadrature; provisional input uncertainties). Remaining: the input uncertainties of the RadCalNet assessment;
    the aerosol model term (spread of the mixtures compatible with the AOT spectrum); the model residuals (coupling
    per window, REPTRAN vs CKD, invRrs reconstruction and SWIR extension of Rrs); the terms found on the matchups
    (thin cirrus, near-infrared term); per-band output and correlations between the terms; cost (two simulations
    per input). *Model gap done* (`u_model`, 20 November 2026, unreleased): the part of the Sentinel-2 residual not
    explained by the physical budget, per glint level, sun zenith class and band; derived at VZA < 12 deg, so
    extrapolated for OLCI (up to 48 deg): an OLCI-specific gap from task 31, not fitted on the matchups it assesses.
18. **HYPERNETS** ([waterhypernet.org/data](https://waterhypernet.org/data/)): reader of the L2 water products
    (hyperspectral Rrs, uncertainties, flags) into the input format; validation of the invRrs reconstruction
    and of the SWIR extension at the sites co-located with AERONET-OC; direct hyperspectral input with its
    uncertainties.

## Tier 4: research and long term

**Next radiative transfer model.** The next rebuild of the TOA LUT should gather in one set of simulations the
changes that each need new radiative transfer runs: viewing angles beyond 48.9 deg and vector RT (13, 21),
line-by-line H2O (19), denser spectral nodes (20), an aerosol model with AERONET-like backscatter if task 10
confirms it, the explicit term above the absorber in the saturated windows (14), and the environment functions of
the adjacency effect (33), computed with the same atmospheres.

19. **H2O absorption table.** REPTRAN absorbs one third less than the CKD of SOS-ABS at 1380 nm and 25-40 %
    more at 720, 900, 1880 and 2150 nm, more than the coupling residual: line-by-line H2O in the strong bands,
    following `scripts/make_o2_lbl_lut.py` for O2.
20. **Spectral sampling of the TOA LUT**: 10 wavelength nodes only (1000, 1600, 2200 nm in the SWIR);
    quantify the interpolation error of the path reflectance with dense radiative transfer simulations and add
    nodes if needed (new LUT, new Zenodo record).
21. **Wider coupling training set**: continental / urban aerosols, other H2O profiles and surface pressures,
    vector radiative transfer; gaps of 684-990 nm (698-712, 736-757, 772-808, 836-890 nm); 18-20 % 95th
    percentiles of the band residual in the saturated bands.
22. **Operational chain and other sensors**: scheduled update of all the sites from `aeronet_oc_db`, quality
    flags, RadCalNet-like hyperspectral TOA product per site and day; Sentinel-3/OLCI, Landsat-8/9,
    PACE/OCI and hyperspectral missions (EnMAP, PRISMA, FLEX). *Started*: daily products of a site
    (`make_products.py`), Sentinel-3 OLCI monitoring (task 31).
33. **Adjacency (environment) effect in the next radiative transfer model.** The LUT (OSOAA, plane-parallel)
    assumes an infinite uniform sea. Land, or water brighter than the target, within the reach of the atmospheric
    point-spread function adds, in the 6S form (Tanre et al. 1981; Vermote et al., 6S),
    dR_env = T(theta_s) [t_dR(theta_v) (<rho>_R - rho_t) + t_dA(theta_v) (<rho>_A - rho_t)] / (1 - S <rho>),
    where <rho>_R and <rho>_A are the surroundings weighted by the molecular and aerosol environment functions and
    rho_t the uniform sea of the LUT. It is neither in the simulation nor in the products; `residual_budget.py`
    takes half of a 6S upper bound.
    *State (5 December 2026):*
    - *6S estimate* (`sixs_terms.py`: 6S functions for a nadir view, reach about 12.5 km for the molecules and
      3.7 km for the aerosols; Natural Earth 10 m land): land weights W_R 0.089 / 0.044 / 0.016 and W_P 1e-3 /
      2e-4 / 0 at VEIT / GABU / CORO (coast at 13 / 23 / 29 km), hence 0.23 / 0.10 / 0.04e-3 at 865 nm for land at
      0.30. The aerosol term vanishes beyond 10 km and the molecular term scales as lambda^-4, so the effect falls
      off steeply in the SWIR.
    - *The reach of the aerosol term was the open question.* With exponential kernels of 12.5 km (25 km) instead of
      3.7 km, the term would have been 2.3 (5.1)e-3 at VEIT, as large as the NIR excess of task 10. The SMART-G
      reference below settles it. Literature: Santer and Schmechtig 2000, Appl. Opt.; Bulgarelli et al. 2014,
      Appl. Opt.; Bulgarelli and Zibordi 2018, RSE, on adjacency effects at mid-latitude coastal sites including
      AAOT. Compare with their values.
    - *SMART-G environment functions (5 December 2026, `scripts/adjacency/smartg_environment.py`,
      `/data/radcalnet/studies/adjacency`).* Backward Monte Carlo, plane-parallel (afglms, 0.1 km layers below 6
      km), land albedo 1 and black sea, 1e7 photons per run (+/- 4e-5 at 865 nm), 443-1610 nm, SZA 20-60, VZA 0
      and 40. Aerosols at AOT(550) 0.1: WASO uniform below H = 0.5-4 km, the default OPAC profiles of
      continental_clean (40 % of the AOT above 2 km, up to 12 km) and maritime_clean, and mineral_transported at
      3-5 km.
      1. *Radial functions* (black sea disk of radius R): share of the environment signal from beyond R at 865 nm,
         nadir (VZA 40):

         | case | 10 km | 13 km | 30 km | 6S, 13 km | 6S, 30 km |
         | --- | --- | --- | --- | --- | --- |
         | molecules only | 43 % (48) | 36 % (41) | 18 % (22) | 33 % | 8 % |
         | WASO, H = 2 km | 8 % (10) | 6 % (8) | 3 % (4) | 6 % | 1.3 % |
         | continental_clean | 14 % (19) | 12 % (15) | 5 % (7) | 6 % | 1.2 % |
         | dust at 3-5 km | 9 % (12) | 7 % (9) | 2.5 % (3) | 4 % | 0.7 % |

         With boundary-layer aerosol the light from more than about 15 km away is scattered by the molecules (the
         aerosol near field is even more compact than in 6S: 70-75 % within 0.2-0.8 km). The 6S molecular
         function is right up to about 10 km, but its tail is too short: the far field is twice the 6S value at
         30 km. Aerosol above the boundary layer (OPAC free troposphere, elevated dust) adds a tail of its own.
         The view angle lengthens every function (x 1.2-1.5 at VZA 40). A fit by three exponentials (rms < 0.01;
         `smartg_radial_fit_865.csv`) has a far term of 5-30 % with lengths of 14-45 km (molecules: 31 % at 46 km).
      2. *Site term* (Natural Earth 10 m land as an albedo map, env=5, +/- 100 km), 865 nm, SZA 40, land reflectance
         0.30, in 1e-3:

         | case | VEIT | GABU | CORO |
         | --- | --- | --- | --- |
         | molecules only | 0.24-0.28 | 0.12-0.18 | 0.06-0.10 |
         | WASO, H = 1-2 km | 0.22-0.33 | 0.13-0.21 | 0.05-0.10 |
         | continental_clean | 0.50-0.77 | 0.30-0.48 | 0.12-0.23 |
         | dust at 3-5 km | 0.49-0.80 | 0.26-0.50 | 0.13-0.19 |

         Ranges are over nadir, east VZA 35 deg and west VZA 20 deg. The 6S values (0.23 / 0.10 / 0.04) hold for
         boundary-layer aerosol within x 1-1.5. The term is x 2-3.5 larger when 40 % of the AOT is above 2 km.
         The largest values are for the oblique east views, whose line of sight leans over the sea: the longer
         path matters more than the side of the view. The sun azimuth changes the term by < 0.02e-3. For land at
         0.40, multiply by 1.33.
      3. *Against the matchups*: the predicted VEIT - CORO difference at 865 nm is +0.15-0.25e-3 for
         boundary-layer aerosol and +0.35-0.6e-3 with aerosol aloft, against -0.13 (S3A) and -0.39e-3 (S3B)
         observed. The first is within the site-to-site scatter; the second needs a compensating term at CORO. The
         land term is therefore 10-35 % of the VEIT excess, not its common part. For a vegetated spectrum
         (0.04 / 0.06 / 0.30 / 0.22), the step from 665 to 865 nm is 0.1-0.6e-3 at VEIT and 0-0.16e-3 at CORO,
         so it is not the step common to the sites either. Other bands at VEIT:
         - 443 nm: 0.45-0.6e-3 for black water. With the real contrast to the sea (about 0.015), it is about
           0.2e-3, 0.15 % of the TOA signal.
         - 1610 nm: 0.01-0.04e-3 for boundary-layer aerosol, 0.25-0.5e-3 with coarse dust aloft.
      4. *CAMS aerosol profiles (5 December 2026, `scripts/adjacency/cams_profiles.py`,
         `/data/radcalnet/studies/adjacency/cams`).* CAMS EAC4 monthly means at 09 UTC (OLCI / MSI overpass),
         2015-2024, at the grid point nearest to each site: the 11 aerosol mass mixing ratios on the 15 pressure
         levels 1000-100 hPa, with a hygroscopic growth of the extinction with the relative humidity, and each
         species scaled to its CAMS AOD(550) (a dry profile as the bound). The profiles are almost the same at the
         three sites:

         | | VEIT | GABU | CORO |
         | --- | --- | --- | --- |
         | AOT above 1 km | 46-69 % (62) | 44-69 % (58) | 45-69 % (59) |
         | AOT above 2 km | 27-44 % (38) | 26-47 % (36) | 27-46 % (36) |
         | height below which 90 % of the AOT lies | 4.1-4.9 km | 3.9-5.1 km | 4.3-5.2 km |
         | dust share of the AOT | 1-19 % | 5-25 % | 4-20 % |

         Ranges are over the months; the yearly median is in brackets. Without the hygroscopic growth, 2-4 points
         more of the AOT lies above 2 km. The share aloft is lowest in December and January and highest from May to
         August (Saharan dust in spring, a deep summer boundary layer and transport). CAMS is therefore close to
         the OPAC continental_clean default (40 % above 2 km), not to the boundary-layer cases. The CAMS AOD(550)
         at the sites (median 0.16-0.18) is 40-60 % above the AERONET-OC monthly medians, but only the shape is
         used. SMART-G site term with the CAMS profile per month, the AERONET-OC monthly median AOT(550) (0.06-0.16)
         and the OPAC WASO phase matrix (extinction forced with `prof_aer`), 865 nm, SZA 40, land 0.30, in 1e-3:

         | view | VEIT | GABU | CORO |
         | --- | --- | --- | --- |
         | nadir | 0.28-0.42 (0.36) | 0.17-0.24 (0.21) | 0.07-0.14 (0.09) |
         | east, VZA 35 | 0.41-0.69 (0.54) | 0.23-0.43 (0.32) | 0.12-0.19 (0.14) |
         | west, VZA 20 | 0.33-0.46 (0.38) | 0.18-0.25 (0.22) | 0.08-0.14 (0.11) |
         | nadir, same AOT, all below 2 km | 0.24-0.30 (0.28) | 0.12-0.18 (0.15) | 0.06-0.11 (0.08) |

         Ranges are over the months, with the yearly median in brackets; the Monte Carlo noise is +/- 0.012e-3. The
         CAMS profile raises the term by a factor of 1.2-1.4 at nadir and 1.4-1.5 for the east views over aerosol
         below 2 km: less than the factor 2-3.5 of the OPAC cases at AOT 0.1, because the AERONET-OC AOT is lower
         in winter, when the profile is also shallowest. The term follows the season: at VEIT, east views, 0.41 in
         December and 0.69e-3 in August, before any seasonal change of the land reflectance. With the CAMS
         profiles, VEIT - CORO is +0.27e-3 at nadir and +0.40e-3 for the east views, against -0.13 / -0.39e-3
         observed in OLCI: the land term stays a site-dependent part of the VEIT excess (15-30 %), not its common
         part. To be checked: the CAMS heights against lidar (CALIOP over the sites; EARLINET Potenza and
         Bucharest; Flentje et al. 2021, GMD, ceilometers; a lidar comparison over Spain finds CAMS too low
         below 2 km, Chazette 2026, AMT, which would lower the term).
    - *The matchups bound it.* The OLCI excess at 865 nm (Oa17, S3A / S3B) is the same at the three sites: VEIT
      2.3 / 1.7, GABU 2.0 / 1.6, CORO 2.4 / 2.1e-3; at VZA 30-40 deg 2.4 / 2.1 / 2.3e-3. A land term of any of the
      reaches above falls by a factor of 3-6 from VEIT to CORO. Views from the land side (sensor west of the
      target, relative azimuth < 90 deg) do not read higher: they are lower at all three sites (VEIT -1.0, GABU -1.8,
      CORO -0.7e-3), which is consistent with the backscatter signature and the season (winter, low AOT) rather
      than with land. The step of the excess from 665 to 709 nm (+0.5 to +0.7e-3 in OLCI at all sites, +1.0e-3 in MSI
      at VEIT and +0.8e-3 at CORO) looks like a red edge but is also the same at the three sites. It is therefore
      more likely in the water reflectance reconstructed between the AERONET-OC bands at 667 and 779 nm (task 32)
      than in vegetation. Unless another site-dependent term compensates, the land term at VEIT is at most about
      0.3-0.7e-3 at 865 nm, as SMART-G gives with the CAMS profiles (below). It is not the main part of the excess, but it is larger than the cirrus term (0.2e-3)
      and of the order of the 1e-3 that the aerosol backscatter leaves unexplained.
    *Work for the next model:*
    1. *Environment functions consistent with the LUT*: backward Monte Carlo with a 3D surface (SMART-G, Ramon et
       al. 2019, JQSRT, which also couples the ocean; libRadtran MYSTIC as a cross-check), molecules and aerosols
       separately. *Started (5 December 2026)*: radial functions, the three site terms and the CAMS monthly
       profiles above. Next:
       - the radcalnet_oc mixtures (WASO_rh0, COAV, MACL) with the vertical profile of the OSOAA LUT (2 km scale
         height by default, to confirm);
       - the CAMS heights against CALIOP and EARLINET at the sites, and the profile per date (CAMS forecast, 60
         model levels) instead of the monthly climatology, for the matchups;
       - the rough sea instead of the black one (reflection of the land light);
       - a check of the plane-parallel geometry at 100 km against the spherical mode of SMART-G. Tabulate f(r, azimuth relative to the view) per wavelength node, aerosol model, AOT node,
       vertical profile (scale heights 1, 2 and 4 km, and an elevated layer), and VZA / VAA node, in radial bins
       out to 100 km. Check against the 6S functions at nadir and against the primary-scattering approximation of
       Santer and Schmechtig (2000).
    2. *Surroundings per site and date*: land reflectance from Sentinel-2 L2A (60 m) or MODIS MCD43A4 (NBAR, 500 m)
       monthly composites instead of a fixed vegetated value (summer cropland of the Po plain can exceed 0.30 at 865 nm,
       so 0.30 is not a safe upper bound). The water of the environment comes from Sentinel-2 / OLCI L2 (GRS), for the Po
       and Danube plumes within the aerosol reach. Use a coastline at least as fine as the Sentinel-2 water mask
       (the Venice lagoon is water). The aerosol profile per site and month is from CAMS (point 4 above).
    3. *In the chain*: per site and month, precompute <rho>_R and <rho>_A for the kernel shapes, so that the run-time
       cost is one interpolation. Add dR_env as a variable of the products and a term of the uncertainty budget
       (task 17, replacing the half bound of `residual_budget.py`), with a flag above a threshold set with the
       budget.
    4. *Validation*: the gradient with the distance to the coast over the AERONET-OC sites at 1-30 km (task 9);
       the season of the land NIR at a fixed geometry; land-side against sea-side lines of sight at large VZA
       (OLCI); the land fingerprint (red edge at 700-750 nm, soil in the SWIR) in the residuals of hyperspectral
       matchups (EnMAP, PRISMA, task 26), which also resolve the near field. Compare at AAOT with the published
       Monte Carlo estimates (Bulgarelli and Zibordi).

## Done

Version 1.5.0 (30 December 2026; the products change at 698-712 nm):

- `gasabs` 0.5: coupling window at 698-712 nm in the default photon path-length table (OLCI Oa11, Sentinel-2 B5).
- Findings of the package review: a missing AOT, or an AOT above 0.8, no longer removes the water signal of the other
  measurements; checks of the monthly cache and of the aerosol mixture; glint in the O2 bands; Earth-Sun day angle.
- Verification kit regenerated with radcalnet_oc 1.5.0 and invRrs 1.6.2.

Version 1.4.0 (20 December 2026; product values unchanged):

- Whitecaps (`Process.compute_whitecaps`, `u_whitecaps`, task 34), foam model of coxmunk 1.11.0.
- Glint uncertainty and flags from `coxmunk.uncertainty` (coxmunk >= 1.11.0), same values.
- Gram-Charlier density of `cm_dir` and `bh2006` fixed (as coxmunk 1.10.0).

Version 1.3.0 (12 December 2026; 1.3.1 and 1.3.2 on 13 December widen the gasabs pin):

- Model gap in the uncertainty budget (`u_model`, task 17).
- Direct and diffuse irradiance at the bottom of the atmosphere (`Process.boa_irradiance`).
- Thuillier (2003) composite solar spectrum (`solar_database='thuillier2003'`).
- Products and site documents (task 30, delivered at revision 2 on 4 December 2026), Sentinel-3 monitoring
  notebook (task 31), O2-A studies (task 26).
- Verification kit of the products (`docs/source/tutorials/data/verification`, `scripts/verification/make_kit.py`,
  tutorial *End-to-end verification of the RadCalNet-OC products*, `tests/test_verification.py`).
- Region of interest at Galata, 300 m pixel contamination (`s3_pixel_contamination.py`), climatology with the
  nearest valid bands (`site_climatology.py`).

Version 1.2.0 (18 November 2026, task 23):

- Pressure scaling of the Rayleigh scattering, on by default (`rayleigh_pressure`), validated with OSOAA at
  +/- 20 hPa (within 0.03 % of the path reflectance for a Rayleigh atmosphere, 0.25 % with AOT 0.1); also
  implemented in GRS and hGRS.
- Direct sunglint, heavy-tailed slope statistics (`cm_iso_t`, `cm_iso_mix`, core coefficient `sigma2_coef`),
  sunglint flags and glint uncertainty (task 16).
- First uncertainty budget (task 17).
- Logging scheme: one logger per module under `radcalnet_oc`, `set_logging`, `--log_level` and `--log_file`.
- Tutorials rerun for version 1.1; first tutorial *Simulate the TOA signal from user settings*.

Version 1.1.0:

- Wind speed as an input variable, interpolated between the LUT wind nodes (1.1.0).
- Spectral extension of Rrs beyond the input (pure water) and hyperspectral reconstruction with invRrs
  (1.1.0).
- Photon path-length coupling of the gaseous absorption with the scattering in 684-990 nm, line-by-line O2
  (1.1.0).
- AERONET-OC data from the shared `aeronet_oc_db` database; Sentinel-2 TOA matchups and their analysis
  (`scripts/s2_toa_matchup`).
