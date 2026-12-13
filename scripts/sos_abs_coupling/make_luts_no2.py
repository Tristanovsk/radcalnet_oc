"""
Set 'no2': coupling of the NO2 absorption with the scattering, by height of the NO2 layer, for the correction
of NO2 in GRS / gasabs.

GRS corrects NO2 (CAMS tcno2) on the whole TOA reflectance with the direct-beam transmittance (gas_coupling.py:
only H2O is coupled). That is right for the stratospheric NO2, above the scattering, but not for the NO2 of the
boundary layer, which the path reflectance hardly crosses: the correction is then too strong on the path
reflectance. This set gives the effective air-mass factor eta = m* / m of each term of the TOA signal (path
reflectance R0, water-leaving term A, downwelling irradiance Ed), for NO2 alone in three positions:

    strat   the background profile of SOS-ABS (fic/SO2-NO2, 5.1e15 molec cm-2, mostly stratospheric)
    bl      strat + 1e16 molec cm-2 in 0-1 km (boundary layer)
    ft      strat + 1e16 molec cm-2 in 2-5 km (free troposphere, transported plumes)

against 'none' (no NO2). The other gases are removed from the profile (mid-latitude summer, -AP.AbsProfile.Type 2
otherwise, regridded with levels at 0.25 / 0.5 / 0.75 km): NO2 is absorbed in SOS-ABS through its cross section
(monochromatic), so T_X(layer) = R_X(layer) / R_X(none) is the exact transmittance of the term. The NO2 is
optically thin (tau < 0.02 for 1e16 molec cm-2), so eta of a layer is
eta_X = ln(T_X(strat) / T_X(layer)) / (m tau_layer), with tau_layer from the direct-beam runs.

Settings of make_luts.py v2 / v3 (scalar, 24 Gauss angles, Cox-Munk 5 m s-1 + albedo 0 / 0.03 / 0.1, exp(-z/2 km)
aerosols), SZA 20/40/55/70, AOT(550) 0.05 / 0.15 / 0.4, WMO maritime and WMO urban aerosols (polluted coasts),
9 wavelengths 364-560 nm (the NO2 band; < 1e-4 beyond in the SOS-ABS no2_test study).

    python make_luts_no2.py check
    runjob -m 6G -n coupling-no2 -- python make_luts_no2.py run [nproc]
    python make_luts_no2.py assemble       # -> $SOS_ABS_DATA/no2/no2_coupling.nc
    python make_luts_no2.py fit            # -> eta table (csv) and summary
    python make_luts_no2.py grs            # rho_w error of the current GRS correction (direct beam, total column)
"""
import os
import sys
import time

import numpy as np
import xarray as xr

ROOT = os.environ.setdefault("SOS_ABS_ROOT", "/DATA/git/vrtc/RadiativeTransferCode-SOS")
sys.path.insert(0, os.path.join(ROOT, "python", "tools"))
import gas_profile as gp  # noqa: E402
import sos_parts as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SOS_ABS_DATA") or next(
    (d for d in (os.path.join(HERE, "data"), "/data/sos_abs_coupling") if os.path.isdir(d)), os.path.join(HERE, "data"))
OUT = os.path.join(DATA, "no2")
WORK, PROF = os.path.join(OUT, "parts"), os.path.join(OUT, "profiles")
CACHE = os.path.join(DATA, "cache")
NC = os.path.join(OUT, "no2_coupling.nc")
CSV = os.path.join(HERE, "gas_coupling_no2.csv")

ATM_TYPE = 2
LAYERS = {"none": None, "strat": None, "bl": (0.0, 1.0), "ft": (2.0, 5.0)}
DC = 1e16                                       # molec cm-2 added in the layer
AEROSOLS = {"maritime": 2, "urban": 3}          # -AER.WMO.Model
# centres of the 5 cm-1 CKD intervals (a wavenumber on the edge of a 250 cm-1 CKD file stops SOS-ABS,
# ERROR_3500, e.g. 400 nm = 25000 cm-1)
WLS = [round(float(1e4 / (5 * np.floor(1e4 / w / 5) + 2.5)), 6) for w in (0.365, 0.38, 0.40, 0.412, 0.443, 0.47, 0.49, 0.51, 0.56)]
SZA = [20., 40., 55., 70.]
AOT = [0.05, 0.15, 0.4]
ALB = [0.0, 0.03, 0.1]
GAS = {"-AP.AbsProfile.Type": 0, "-AP.SpectralResol": 5.0, "-SOS.AbsModeCKD": 1}
BASE = {"-ANG.Rad.NbGauss": 24, "-ANG.Aer.NbGauss": 40, "-SOS.View.Dphi": 5, "-SOS.OutputAlt": -1.0,
        "-SOS.Ipolar": 0, "-AP.Psurf": 1013., "-AP.HR": 8.0,
        "-AP.AerProfile.Type": 1, "-AP.AerHS.HA": 2.0,
        "-AER.Model": 1, "-AER.Waref": 0.55,
        "-SURF.Type": 1, "-SURF.Ind": 1.33, "-SURF.Glitter.Wind": 5.0}
SZA_TG = [0.0, 60.0]                            # direct beam: tau of each layer (m = 1, 2)
TGBASE = {**BASE, "-ANG.Rad.NbGauss": 8, "-SOS.View.Dphi": 30, "-SOS.IGmax": 1, "-SURF.Type": 0,
          "-SURF.Alb": 0.0, "-AER.AOTref": 0.1}
FILES = {"tgdir": (TGBASE, {"-ANG.Thetas": SZA_TG}),
         "toa": (BASE, {"-ANG.Thetas": SZA, "-AER.AOTref": AOT, "-SURF.Alb": ALB})}


def profile(layer):
    """NO2 only (other gases at 0), mid-latitude summer temperatures and pressures."""
    p = gp.regrid(gp.standard(ATM_TYPE), gp.near_surface_grid())
    for g in ("H2O", "CO2", "O3", "N2O", "CO", "CH4", "O2", "SO2"):
        p[g] = np.zeros_like(p[g])
    if layer == "none":
        p["NO2"] = np.zeros_like(p["NO2"])
    elif LAYERS[layer]:
        zb, zt = LAYERS[layer]
        unit = gp.column(gp.add_layer({**p, "NO2": np.zeros_like(p["NO2"])}, "NO2", 1.0, zb, zt), "NO2")
        p = gp.add_layer(p, "NO2", DC / unit, zb, zt)
    return p


def profile_file(layer):
    os.makedirs(PROF, exist_ok=True)
    return gp.write(profile(layer), os.path.join(PROF, f"no2_{layer}.txt"))


def params(kind, layer, aer, wl):
    base, _ = FILES[kind]
    return {**base, **GAS, "-AP.AbsProfile.UserFile": profile_file(layer), "-AER.WMO.Model": AEROSOLS[aer],
            "-SOS_Main.Wa": wl}


def part_file(kind, layer, aer, wl):
    return os.path.join(WORK, f"{kind}_{layer}_{aer}_wl{wl:.6f}.nc")


def tasks():
    t = [("tgdir", l, "maritime", w) for l in LAYERS for w in WLS]
    return t + [("toa", l, a, w) for a in AEROSOLS for l in LAYERS for w in WLS]


def make_part(kind, layer, aer, wl):
    return lambda n: sp.lut(FILES[kind][1], params(kind, layer, aer, wl), part_file(kind, layer, aer, wl),
                            {"layer": layer, "aerosol": aer, "wl": wl}, nproc=n, cache=CACHE)


def check():
    print(f"{len(tasks())} parts, {sum(int(np.prod([len(v) for v in FILES[k][1].values()])) for k, *_ in tasks())} runs")
    for l in LAYERS:
        p = profile(l)
        print(f"{l:6s} NO2 {gp.column(p, 'NO2'):.3e} molec cm-2 (0-1 km {gp.column({**p, 'NO2': np.where(p['alt'] <= 1.0, p['NO2'], 0)}, 'NO2'):.2e})")
    os.makedirs(CACHE, exist_ok=True)
    one = {"-ANG.Thetas": 40.0, "-AER.AOTref": 0.15, "-SURF.Alb": 0.03}
    r = {l: sp.timed_run({**params("toa", l, "maritime", WLS[4]), **one}, f"443 nm {l:6s}") for l in LAYERS}
    full = {**BASE, "-AP.AbsProfile.Type": 2, "-AP.SpectralResol": 5.0, "-SOS.AbsModeCKD": 1,
            "-AER.WMO.Model": 2, "-SOS_Main.Wa": 0.443, **one}
    sp.timed_run(full, "443 nm Type 2, all gases")
    print(f"TOA transmittance (albedo 0.03, SZA 40, nadir): strat/none {r['strat'] / r['none']:.5f}, "
          f"bl/strat {r['bl'] / r['strat']:.5f}, ft/strat {r['ft'] / r['strat']:.5f}")


def run(nproc):
    for d in (WORK, CACHE):
        os.makedirs(d, exist_ok=True)
    todo = [t for t in tasks() if not os.path.exists(part_file(*t))]
    sp.run([(t, make_part(*t)) for t in todo], nproc, 36, "make_luts_no2")


def assemble():
    out = {}
    for kind in FILES:
        files = [part_file(*t) for t in tasks() if t[0] == kind]
        ds = xr.combine_by_coords([xr.open_dataset(f) for f in files], combine_attrs="drop")
        for c in ("layer", "aerosol"):
            ds[c] = ds[c].values.astype(str)
            ds[c].encoding = {}
        out[kind] = ds
    tg = out["tgdir"].flux_dir_down.squeeze(drop=True)
    toa = out["toa"].rename({k: v for k, v in (("thetas", "sza"), ("aot_ref", "aot550")) if k in out["toa"].dims})
    ds = toa.assign(flux_dir_tg=tg.rename({k: "sza_tg" for k in ("sza", "thetas") if k in tg.dims}))
    ds.attrs.update({"title": "SOS-ABS: NO2 coupling with scattering, by height of the NO2 layer",
                     "layers": str(LAYERS), "dc_molec_cm2": DC, "settings": str(BASE),
                     "history": f"make_luts_no2.py assemble {time.strftime('%F %T')}"})
    os.makedirs(OUT, exist_ok=True)
    sp.sosabs.write_netcdf(ds, NC)
    print(NC, dict(ds.sizes))


def decompose(ds):
    """R0 (black surface), A (transmitted term) and Ed-like S from the three albedos (as the tutorial)."""
    mu0 = np.cos(np.radians(ds.sza))
    R = ds.I_up / mu0
    R0 = R.sel(albedo=0.0)
    dR = (R - R0).sel(albedo=[a for a in ALB if a > 0])
    y, x = dR.albedo / dR, dR.albedo
    b = ((x - x.mean()) * (y - y.mean("albedo"))).sum("albedo") / ((x - x.mean()) ** 2).sum()
    a = y.mean("albedo") - b * x.mean()
    return R0, 1 / a, ds.flux_tot_down.sel(albedo=0.0) if "flux_tot_down" in ds else None


def fit(vza=30.0, azi=90.0):
    """eta of R0, A and Ed per wavelength, layer, aerosol, SZA, AOT; summary and csv."""
    ds = xr.open_dataset(NC).sel(vza=vza, method="nearest").sel(azi=azi, method="nearest")
    tg = ds.flux_dir_tg
    mu = np.cos(np.radians(tg.sza_tg))
    tau = -np.log(tg / tg.sel(layer="none")) * mu                      # vertical NO2 optical thickness
    tau_layer = (tau.sel(layer=["bl", "ft"]) - tau.sel(layer="strat")).mean("sza_tg")
    R0, A, Ed = decompose(ds)
    m0 = 1 / np.cos(np.radians(ds.sza))
    m = m0 + 1 / np.cos(np.radians(vza))
    rows = {}
    for name, X, mm in (("R0", R0, m), ("A", A, m), ("Ed", Ed, m0)):
        if X is None:
            continue
        t = X.sel(layer=["bl", "ft"]) / X.sel(layer="strat")
        rows[name] = -np.log(t) / (mm * tau_layer)
    eta = xr.Dataset(rows)
    eta = eta.drop_vars([c for c in eta.coords if c not in eta.dims])
    eta.to_dataframe().to_csv(CSV.replace(".csv", "_full.csv"))
    import pandas as pd
    pd.set_option("display.width", 250)
    for term in eta.data_vars:
        print(f"\neta of {term} (SZA 40, AOT550 0.15 / 0.4):")
        t = eta[term].sel(sza=40.0, aot550=[0.15, 0.4]).to_dataframe().unstack(["layer", "aerosol", "aot550"])[term]
        t.index = [f"{w * 1e3:.0f}" for w in t.index]
        print(t.round(3).to_string())
        print(f"  range over SZA 20-70 and AOT: bl {float(eta[term].sel(layer='bl').min()):.3f}-{float(eta[term].sel(layer='bl').max()):.3f}, "
              f"ft {float(eta[term].sel(layer='ft').min()):.3f}-{float(eta[term].sel(layer='ft').max()):.3f}")
    eta.median(["sza", "aot550", "aerosol"]).to_dataframe().to_csv(CSV)
    print(CSV)


def grs(vza=30.0, azi=90.0, aot=0.15):
    """rho_w error of the GRS NO2 correction: the whole TOA reflectance divided by the direct-beam transmittance of
    the total NO2 column (layer + background), then rho_w retrieved with R0 and A of the NO2-free atmosphere."""
    import pandas as pd
    pd.set_option("display.width", 220)
    ds = xr.open_dataset(NC).sel(vza=vza, method="nearest").sel(azi=azi, method="nearest")
    tg = ds.flux_dir_tg
    tau = (-np.log(tg / tg.sel(layer="none")) * np.cos(np.radians(tg.sza_tg))).mean("sza_tg")
    m = 1 / np.cos(np.radians(ds.sza)) + 1 / np.cos(np.radians(vza))
    R = ds.I_up / np.cos(np.radians(ds.sza))
    ref = R.sel(layer="none")
    r0, a = ref.sel(albedo=0.0), (ref.sel(albedo=0.03) - ref.sel(albedo=0.0)) / 0.03
    e = 1e3 * ((R / np.exp(-m * tau)).sel(albedo=0.03) - r0) / a - 30.0
    t = e.sel(layer=["strat", "bl", "ft"], aot550=aot).to_dataframe(name="e").e.unstack("wl")
    t.columns = [f"{w * 1e3:.0f}" for w in t.columns]
    print(f"rho_w error (x1e-3) of the GRS NO2 correction, AOT550 {aot}, VZA {vza:.0f}, azimuth {azi:.0f}:")
    print(t.round(2).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        {"check": check, "assemble": assemble, "fit": fit, "grs": grs}.get(cmd, lambda: sys.exit(__doc__))()
