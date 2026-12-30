# RadCalNet-OC products: end-to-end verification kit

This folder lets you check that your installation (or your own implementation) of the RadCalNet-OC production
chain gives the official products. You run the chain on a small input file and compare your output files with
the reference files given here. No knowledge of the physics is needed.

The tutorial *End-to-end verification of the RadCalNet-OC products* of the documentation
(<https://radcalnet-oc.readthedocs.io>, section *AERONET-OC and RadCalNet-OC products*) runs the same steps
with explanations and figures.

## Content

```
verification/
├── README.md                this file
├── input/
│   └── VEIT_lev20_verification_input.nc     the input: 28 measurements of 3 days
├── reference/               the expected output (official products of these 3 days)
│   ├── daily/VEIT/2025/03/10/VEIT_radcalnet-oc_lev20_20250310_inc10nm_res10nm.nc
│   ├── daily/VEIT/2025/04/02/...
│   ├── daily/VEIT/2025/07/02/...
│   ├── daily_glint_filtered/VEIT/2025/03/10/...
│   └── daily_glint_filtered/VEIT/2025/04/02/...     (no file for 2025/07/02: see "Sunglint masking")
├── run_chain.py             runs the production chain on the input
└── check_products.py        compares your output with the reference
```

## What goes in and what comes out

**Input.** One file with one record per measurement of the AERONET-OC station AAOT (Venice, Italy; RadCalNet site
code VEIT), Level 2.0, on 10 March, 2 April and 2 July 2025 (dimension `time`): the state of the atmosphere
(water vapour `tcwv`, ozone `tco3`, NO2 `tcno2`, surface `pressure`, aerosols `aot550`, `aot865`, `ang_exp`,
`naot`), the `wind` speed, the Sun position `sza_aeronet`, and the colour of the water measured in 11 bands,
`Rrs_Lwn` (with `chl`). In operations, this file is read from the AERONET-OC database
(`radcalnet_oc.aeronet_oc.aeronet_inputs`).

**Output.** One file per day (`daily`), with, for each measurement, the reflectance of the Earth seen by a
satellite looking straight down (top-of-atmosphere reflectance), every 10 nm from 350 to 2490 nm (215 bands,
dimension `wl`). The main variables are:

| variable | what it is |
| --- | --- |
| `Rtoa_glint` | top-of-atmosphere reflectance, including the sunglint: **the product** |
| `Rtoa` | the same without the sunglint |
| `Rglint`, `Rglint_unc` | the sunglint part and its uncertainty |
| `glint_flags` | sunglint level of the measurement (bits, see below) |
| `glint_uncertain` | 1 in the bands where the sunglint is uncertain |
| `Rrs`, `aerosol_combination` | intermediate results: water reflectance, aerosol mixture |
| `tcwv`, `tco3`, `aot550`... | copies of the inputs |

A second copy, `daily_glint_filtered`, keeps only the measurements not affected by strong sunglint.

## Sunglint masking

The sunglint is the reflection of the Sun on the waves. When it is strong, the simulated reflectance is too
uncertain for calibration, so these measurements are removed from the `daily_glint_filtered` copy.

`glint_flags` is a sum of bits:

| bit value | name | meaning |
| --- | --- | --- |
| 1 | `glint_low` | sunglint above 1 % of the signal at 865 nm |
| 2 | `glint_moderate` | sunglint above 10 % of the signal at 865 nm |
| 4 | `glint_high` | sunglint above 50 % of the signal at 865 nm |
| 8 | `glint_near_specular` | the satellite looks less than 30° from the mirror reflection of the Sun |

**Rule:** a measurement is removed when `glint_flags & (2 | 8) != 0`, i.e. when the bit `glint_moderate` (2) or
the bit `glint_near_specular` (8) is set (a high glint, 4, always comes with 2). A day without any measurement
left has **no file** in `daily_glint_filtered`.

The three days of the kit cover the three cases:

| day | measurements | kept in `daily_glint_filtered` | why |
| --- | --- | --- | --- |
| 2025-03-10 | 10 (11 in the input) | 10 | Sun low (zenith angle 49-61°): low sunglint only (flag 1) |
| 2025-04-02 | 7 | 1 | Sun higher, wind 5-6 m/s: moderate sunglint (flags 3) except the last measurement (flag 1) |
| 2025-07-02 | 10 | 0 (no file) | Sun high (zenith angle 23-31°): moderate or high sunglint, near-specular geometry for 8 of them (flags 3, 11 or 15) |

## How to run

1. Get the repository (this folder is `docs/source/tutorials/data/verification`) and install radcalnet_oc with
   invRrs **1.6.2**, the version of the reference (see the installation page of the documentation):

   ```
   git clone https://github.com/Tristanovsk/radcalnet_oc.git
   cd radcalnet_oc
   pip install "git+https://github.com/Tristanovsk/invRrs.git@v1.6.2"
   pip install ".[invrrs]"
   cd docs/source/tutorials/data/verification
   ```

   The full top-of-atmosphere look-up table (about 1 GB, `toa_lut_opac_wind_v3.nc`) is downloaded the first time;
   check it with `radcalnet_oc_config`. With the light look-up table used when the full one is missing, the
   check fails.

2. Run the chain (about 1-2 minutes and 1 GB of memory):

   ```
   python run_chain.py input/VEIT_lev20_verification_input.nc my_products
   ```

   It prints, per month, the number of days, of measurements and of measurements kept after the sunglint filter:
   10/10, 7/1 and 10/0 (the fit of one of the 11 measurements of 10 March does not converge: it is dropped).

3. Compare:

   ```
   python check_products.py my_products
   ```

   The last line is `PASSED` or `FAILED` (exit code 0 or 1). `check_products.py` needs only numpy, pandas and
   xarray: it also checks the files of another implementation, if they have the same tree, names and units.

## What is checked, and tolerances

1. The same files in `daily` and `daily_glint_filtered` (the sunglint masking is checked here and by the times).
2. In each file, the same measurement times.
3. Each variable of the reference: present, same dimensions, and `|yours - reference| <= absolute + relative x
   |reference|` everywhere; the flags (`glint_flags`, `glint_uncertain`) must be equal.

| variables | absolute | relative |
| --- | --- | --- |
| `Rtoa`, `Rtoa_glint`, `Ratm`, `Rglint`, `Rglint_unc` | 1e-5 | 0.1 % |
| `Rrs` | 1e-6 sr-1 | 0.1 % |
| `Ed`, `E0` | 0 | 0.01 % |
| `aerosol_combination` | 0.001 | 0 |
| `spm_norm_invrrs` (not well constrained in clear water) | 2e-3 | 1 % |
| `chl_invrrs`, `rmsd_invrrs`, `bbp_nir` | (small) | 1 % |
| others (inputs, geometry) | 1e-6 | 0.01 % |

With the same versions, a rerun gives identical files (all differences 0). Small differences within the
tolerances can come from other versions of numpy or scipy.

## If the check fails

- **`Rrs`, `chl_invrrs`... fail, and then `Rtoa`, `Rtoa_glint`**: another invRrs version is installed (with invRrs
  1.4, `Rrs` differs by up to 7e-5 sr-1, and the 11 measurements of 10 March are kept). Install invRrs 1.6.2; the
  version used is in the attribute `invrrs_version` of the files.
- **`Ratm` and `Rtoa` fail at 700 and 710 nm only, `Rglint` near 690 and 760 nm**: a radcalnet_oc before 1.5.0 or a
  gasabs before 0.5.0 (attributes `radcalnet_oc_version`, `gasabs_version`).
- **`Ratm`, `Rtoa` fail but not `Rrs`**: another look-up table (attribute `toa_lut`) or other options of the
  simulation (attributes `o2_model`, `gas_coupling`, `solar_database`...): compare the global attributes of your
  files with those of the reference.
- **Files or times differ in `daily_glint_filtered` only**: the sunglint masking (rule above).

## Reference versions

The reference files were made on 30 December 2026 with radcalnet_oc 1.5.0, invRrs 1.6.2, gasabs 0.5.0, coxmunk 1.13.0,
the TOA look-up table `toa_lut_opac_wind_v3.nc` (DOI 10.5281/zenodo.23394202), Python 3.12.4, numpy 2.5.5, scipy
1.18.1, xarray 2026.12.0; all the settings are in the global attributes of the files. The check also passes with numpy
2.3.5, scipy 1.16.2 and xarray 2026.9.0. The files are rebuilt with `scripts/verification/make_kit.py` of the repository
(needs the AERONET-OC database). The former reference (radcalnet_oc 1.2.0, invRrs 1.4.0) is in the releases 1.3.0 to
1.4.0.
