"""SOS-ABS coupled simulations at 698-712 nm: the gap of set v2 of radcalnet_oc scripts/sos_abs_coupling/make_luts.py.

Same grid and fixed parameters as set v2 (copied from make_luts.py), wavelengths every 0.5 nm, plus bridge wavelengths
of the v2 windows (698 and 712 nm, in the gap grid; 718, 724, 730 nm) to check the present SOS-ABS code against v2.
Usage: SOS_ABS_ROOT=<worktree> python run_700.py OUTDIR CACHE N_WORKERS [--smoke]
"""
import os, sys, time
import numpy as np
ROOT = os.environ["SOS_ABS_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "python"))
import sosabs
assert os.path.abspath(sosabs.__file__).startswith(os.path.abspath(ROOT)), sosabs.__file__
OUT, CACHE, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
SMOKE = "--smoke" in sys.argv
WL = np.r_[np.arange(698, 712 + 1e-6, 0.5), 718., 724., 730.] * 1e-3
H2O = [0.5, 2.0, 4.0]
SZA, AOT, ALB = [20., 40., 55., 70.], [0.05, 0.15, 0.4], [0.0, 0.03, 0.1]
SZA_TG = np.degrees(np.arccos(1 / np.array([1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5., 6., 7., 8.5, 10.])))
if SMOKE:
    WL, H2O, SZA, AOT = np.array([0.705, 0.712, 0.724]), [2.0], [40.], [0.05]
ABS = {"-AP.AbsProfile.Type": 2, "-AP.SpectralResol": 5.0, "-SOS.AbsModeCKD": 1}
NOABS = {"-AP.AbsProfile.Type": 7}
BASE = {"-ANG.Rad.NbGauss": 24, "-ANG.Aer.NbGauss": 40, "-SOS.View.Dphi": 5, "-SOS.OutputAlt": -1.0,
        "-SOS.Ipolar": 0, "-AP.Psurf": 1013., "-AP.HR": 8.0, "-AP.AerProfile.Type": 1, "-AP.AerHS.HA": 2.0,
        "-AER.Model": 1, "-AER.WMO.Model": 2, "-AER.Waref": 0.55, "-AER.AOTref": 0.1,
        "-SURF.Type": 1, "-SURF.Ind": 1.33, "-SURF.Glitter.Wind": 5.0, "-SURF.Alb": 0.0}
TG = {**BASE, "-ANG.Rad.NbGauss": 8, "-SOS.View.Dphi": 30, "-SOS.IGmax": 1, "-SURF.Type": 0}
W, U = {"-SOS_Main.Wa": WL}, {"-AP.H2O": H2O}
G = {"-ANG.Thetas": SZA, "-AER.AOTref": AOT, "-SURF.Alb": ALB}
T = {"-ANG.Thetas": SZA_TG}
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
for name, grid, fixed in [("tgdir_abs.nc", {**W, **U, **T}, {**TG, **ABS}), ("tgdir_noabs.nc", {**W, **T}, {**TG, **NOABS}),
                          ("noabs.nc", {**W, **G}, {**BASE, **NOABS}), ("abs.nc", {**W, **U, **G}, {**BASE, **ABS})]:
    out = os.path.join(OUT, name)
    if os.path.exists(out):
        print("exists:", out); continue
    t0 = time.time(); n = int(np.prod([len(v) for v in grid.values()]))
    print(f"{name}: {n} runs ...", flush=True)
    ds = sosabs.build_lut(grid=grid, fixed=fixed, outfile=out + ".part.nc", n_workers=N, cache_dir=CACHE, verbose=False,
                          backend="exe", root=ROOT)
    bad = int(ds.attrs["n_failed_runs"])
    if bad:
        sys.exit(f"{name}: {bad} failed runs (kept as {out}.part.nc)")
    os.rename(out + ".part.nc", out)
    print(f"{name}: done in {time.time() - t0:.0f} s, 0 failed; {ds.attrs['sos_code_version']}", flush=True)
