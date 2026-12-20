"""
Set 'alt': the v2 / v3 / v5 simulations over an elevated surface (lakes at altitude), for a surface-altitude
term of the photon path-length coupling (gas_coupling_ppld*.csv of gasabs, fitted at 1013 hPa only).

Same settings as make_luts.py v2 / v3 / v5 (WMO maritime aerosols exp(-z/2 km), Cox-Munk 5 m s-1 + Lambertian
albedo, scalar, CKD 5 cm-1 mode 1, same grids of H2O, SZA, AOT and albedo) except the atmosphere: the
mid-latitude summer profile (-AP.AbsProfile.Type 2 of v2 / v3) above the surface altitude z0, given as a user
profile (gas_profile.elevated of SOS-ABS python/tools: the levels below z0 removed, the surface at z0), with
-AP.Psurf the pressure of the profile at z0 (SOS-ABS scales its Rayleigh optical thickness with it). The water
vapour column -AP.H2O is the column above the surface, as the CAMS tcwv; the other columns follow the profile
(the ozone column is almost unchanged, unlike a -AP.Psurf scaling of the sea-level profile).

z0 = 1.5, 3 and 4.5 km; z0 = 0 is the v2 / v3 / v5 sets (a user profile cut at 0 km reproduces Type 2, see
check). Channels: one out of WL_STRIDE (8) of the wavelengths of v2, v3 and v5.

Each (z0, wavelength, file) is one part (restart: parts already written are skipped); assemble writes, per
altitude, the four files of the other sets (tgdir_abs.nc, tgdir_noabs.nc, noabs.nc, abs.nc) in
$SOS_ABS_DATA/alt/z<z0>, z0.0 being the selected wavelengths of v2 / v3 / v5.

    python make_luts_altitude.py check
    runjob -m 8G -n coupling-alt -- python make_luts_altitude.py run [nproc]
    python make_luts_altitude.py assemble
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
OUT = os.path.join(DATA, "alt")
WORK, PROF = os.path.join(OUT, "parts"), os.path.join(OUT, "profiles")
CACHE = os.path.join(DATA, "cache")

ATM_TYPE = 2                           # mid-latitude summer, as v2 / v3 / v5
Z0 = [1.5, 3.0, 4.5]
SETS = ("v2", "v3", "v5")
WL_STRIDE = 8                          # 96 channels: about 41 000 TOA runs of ~10 s (8 h on 12 processes)

# settings of make_luts.py (v2 / v3 / v5)
H2O = [0.5, 2.0, 4.0]
SZA = [20., 40., 55., 70.]
AOT = [0.05, 0.15, 0.4]
ALB = [0.0, 0.03, 0.1]
ABS = {"-AP.SpectralResol": 5.0, "-SOS.AbsModeCKD": 1}
NOABS = {"-AP.AbsProfile.Type": 7}
BASE = {"-ANG.Rad.NbGauss": 24, "-ANG.Aer.NbGauss": 40, "-SOS.View.Dphi": 5, "-SOS.OutputAlt": -1.0,
        "-SOS.Ipolar": 0, "-AP.HR": 8.0,
        "-AP.AerProfile.Type": 1, "-AP.AerHS.HA": 2.0,
        "-AER.Model": 1, "-AER.WMO.Model": 2, "-AER.Waref": 0.55, "-AER.AOTref": 0.1,
        "-SURF.Type": 1, "-SURF.Ind": 1.33, "-SURF.Glitter.Wind": 5.0, "-SURF.Alb": 0.0}
SZA_TG = np.degrees(np.arccos(1 / np.array([1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5., 6., 7., 8.5, 10.])))
TGBASE = {**BASE, "-ANG.Rad.NbGauss": 8, "-SOS.View.Dphi": 30, "-SOS.IGmax": 1, "-SURF.Type": 0}
FILES = {"tgdir_abs": (TGBASE, True, {"-AP.H2O": H2O, "-ANG.Thetas": list(SZA_TG)}),
         "tgdir_noabs": (TGBASE, False, {"-ANG.Thetas": list(SZA_TG)}),
         "noabs": (BASE, False, {"-ANG.Thetas": SZA, "-AER.AOTref": AOT, "-SURF.Alb": ALB}),
         "abs": (BASE, True, {"-AP.H2O": H2O, "-ANG.Thetas": SZA, "-AER.AOTref": AOT, "-SURF.Alb": ALB})}


def wavelengths():
    """One wavelength (um) out of WL_STRIDE of the sets v2, v3, v5, and the set of each."""
    out = []
    for s in SETS:
        with xr.open_dataset(os.path.join(DATA, s, "abs.nc")) as ds:
            out += [(float(w), s) for w in ds.wl.values]
    out.sort()
    return out[::WL_STRIDE]


def psurf(z0):
    p = gp.standard(ATM_TYPE)
    return float(np.exp(np.interp(z0, p["alt"], np.log(p["p"]))))


def profile_file(z0):
    os.makedirs(PROF, exist_ok=True)
    return gp.write(gp.elevated(gp.standard(ATM_TYPE), z0),
                    os.path.join(PROF, f"type{ATM_TYPE}_z{z0:.1f}.txt"))


def params(kind, z0, wl):
    base, absorb, _ = FILES[kind]
    par = {**base, "-SOS_Main.Wa": wl, "-AP.Psurf": round(psurf(z0), 2)}
    if absorb:
        par.update({**ABS, "-AP.AbsProfile.Type": 0, "-AP.AbsProfile.UserFile": profile_file(z0)})
    else:
        par.update(NOABS)
    return par


def part_file(z0, wl, kind):
    return os.path.join(WORK, f"z{z0:.1f}_{kind}_wl{wl:.6f}.nc")


def tasks():
    return [(z, w, k) for z in Z0 for w, _ in wavelengths() for k in FILES]


def make_part(z0, wl, kind):
    return lambda n: sp.lut(FILES[kind][2], params(kind, z0, wl), part_file(z0, wl, kind), {"wl": wl},
                            nproc=n, cache=CACHE)


def check():
    wls = wavelengths()
    print(f"{len(wls)} wavelengths ({', '.join(f'{s}: {sum(1 for _, x in wls if x == s)}' for s in SETS)}), "
          f"{len(tasks())} parts, "
          f"{len(Z0) * len(wls) * sum(int(np.prod([len(v) for v in f[2].values()])) for f in FILES.values())} runs")
    for z0 in [0.0] + Z0:
        e = gp.elevated(gp.standard(ATM_TYPE), z0)
        print(f"z0 {z0:.1f} km: Psurf {psurf(z0):7.2f} hPa, T {e['t'][0]:.1f} K, "
              f"H2O {gp.column(e, 'H2O') * 18.015 / 6.022e23:.2f} g cm-2, O3 {gp.column(e, 'O3') / 2.687e16:.0f} DU")
    os.makedirs(CACHE, exist_ok=True)
    one = {"-AP.H2O": 2.0, "-ANG.Thetas": 40.0, "-AER.AOTref": 0.15, "-SURF.Alb": 0.03}
    for wl in (0.76075, 0.93995):
        wl = min((w for w, _ in wls), key=lambda w: abs(w - wl))
        t2 = {**BASE, **ABS, "-AP.AbsProfile.Type": 2, "-AP.Psurf": 1013., "-SOS_Main.Wa": wl, **one}
        sp.timed_run(t2, f"{wl * 1e3:8.3f} nm  Type 2 (v2 / v3)      ")
        for z0 in (0.0, 3.0):
            sp.timed_run({**params("abs", z0, wl), **one}, f"{wl * 1e3:8.3f} nm  cut profile z0 {z0:.1f} km")


def run(nproc):
    for d in (WORK, CACHE):
        os.makedirs(d, exist_ok=True)
    todo = [t for t in tasks() if not os.path.exists(part_file(*t))]
    sp.run([(t, make_part(*t)) for t in todo], nproc, 108, "make_luts_altitude")


def assemble():
    wls = wavelengths()
    for z0 in [0.0] + Z0:
        d = os.path.join(OUT, f"z{z0:.1f}")
        os.makedirs(d, exist_ok=True)
        for kind in FILES:
            out = os.path.join(d, f"{kind}.nc")
            if z0 == 0.0:
                parts = []
                for s in SETS:
                    with xr.open_dataset(os.path.join(DATA, s, f"{kind}.nc")) as ds:
                        w = [x for x, ss in wls if ss == s]
                        parts.append(ds.sel(wl=w, method="nearest").load())
                # the coordinates of v2 / v3 / v5 (Gauss viewing angles, SZA) differ by float precision
                # (< 0.01): put the sets on the coordinates of the first one (a plain concat joined them,
                # 48 viewing angles instead of 24)
                for c in parts[0].dims:
                    if c == "wl":
                        continue
                    ref = parts[0][c].values
                    for p in parts[1:]:
                        if len(p[c]) != len(ref) or np.abs(p[c].values - ref).max() > 0.01:
                            raise ValueError(f"{kind}: the sets differ in {c}")
                    parts = [parts[0]] + [p.assign_coords({c: ref}) for p in parts[1:]]
                gw = parts[0].get("gauss_weight")
                parts = [p.drop_vars("gauss_weight", errors="ignore") for p in parts]
                ds = xr.concat(parts, "wl", join="exact").sortby("wl")
                if gw is not None:
                    ds["gauss_weight"] = gw
            else:
                ds = xr.combine_by_coords([xr.open_dataset(part_file(z0, w, kind)) for w, _ in wls],
                                          combine_attrs="drop")
            ds.attrs.update({"set": "alt", "z0_km": z0, "psurf_hPa": psurf(z0), "atm_type": ATM_TYPE,
                             "history": f"make_luts_altitude.py assemble {time.strftime('%F %T')}"})
            sp.sosabs.write_netcdf(ds, out)
            print(out, dict(ds.sizes))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        {"check": check, "assemble": assemble}.get(cmd, lambda: sys.exit(__doc__))()
