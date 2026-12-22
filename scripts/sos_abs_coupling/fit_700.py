"""Photon path-length coefficients of one window, with coupling.py and ppld.py of this folder.
Usage: fit_700.py LUT_DIR NAME WL_MIN WL_MAX OUT_CSV [REFERENCE_ROW]
Also prints the error of the transmittances (coupled simulation as reference): fitted row, direct beam (present state in
698-712 nm), REFERENCE_ROW of gas_coupling_ppld.csv (extrapolation used on 22 December 2026)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xarray as xr, gasabs
import coupling as cp, ppld
d, name, lo, hi, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
ref = sys.argv[6] if len(sys.argv) > 6 else None
cp.WINDOWS = {name: (lo, hi)}; cp.H2O_WINDOWS = (name,)
op = cp.open_lut
cp.open_lut = lambda p: op(p).pipe(lambda x: x.sel(wl=(x.wl >= lo) & (x.wl <= hi)))
eff = cp.effective(cp.load(d))
a, rms = ppld.exponential_sum(eff["tg"])
print(f"{name}: {eff['tg'].sizes['wl']} wavelengths, exponential sums max rms {float(rms.max()):.1e}")
model = ppld.fit_all(eff, a)
tab = ppld.table_frame(model); tab.to_csv(out, index=False, float_format="%.6g"); print(tab.to_string())
models = {"fit": model}
import pandas as pd
if ref:
    t = pd.read_csv(gasabs.GAS_COUPLING_PPLD_FILE, comment="#"); m = dict(coefs={}, ranges={}, windows={name: (lo, hi)})
    for r in t[t.window == ref].itertuples():
        m["coefs"][(name, r.term)] = (np.array([r.c0, r.c1, r.c2, r.c3]), np.array([r.s0, r.s1, r.s2, r.s3]))
        m["ranges"][(name, r.term)] = {k: getattr(r, k) for k in ("m_min", "m_max", "aot_min", "aot_max", "h2o_min", "h2o_max")}
    models[ref] = m
T = eff["T"]
for k, v in (("atm", "Tatm"), ("w", "Tw"), ("Ed", "TEd")):
    t0 = T.Tg_m0 if k == "Ed" else T.Tg_m
    res = {"direct": t0, **{n: ppld.apply(eff, m, a, k) for n, m in models.items()}}
    # band mean over the window, then statistics over geometry, aot and water vapour
    print(k, "window mean, simulation", round(float(T[v].mean("wl").mean()), 4), "| model - simulation (bias, rms, 1e-3):",
          {n: (round(1e3 * float((x - T[v]).mean("wl").mean()), 2), round(1e3 * float(((x - T[v]).mean("wl") ** 2).mean() ** .5), 2)) for n, x in res.items()})
