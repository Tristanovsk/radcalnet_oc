"""
Surface-altitude term of the photon path-length coupling (set 'alt' of make_luts_altitude.py).

The PPLD coefficients (gas_coupling_ppld*.csv) were fitted at sea level (1013 hPa). Over an elevated surface
(lakes), the absorber column above the surface changes and so does its vertical distribution relative to the
scatterers (less Rayleigh and aerosol below the gas). This script, on the 96 channels of the set 'alt'
(z0 = 0, 1.5, 3, 4.5 km, mid-latitude summer cut at z0, same grids as v2 / v3 / v5):

1. fits the PPLD model (ppld.fit_term, windows of fullrange.py) at each altitude separately;
2. applies the sea-level fit to the elevated surfaces: absolute error on the transmittance of each term
   (T_atm of the path reflectance, T_w of the water-leaving term, T_Ed), against the refit and the decoupled
   (direct-beam) model;
3. fits one model per window and term with a linear altitude term, eta and s2 = ... + c4 z0 (km), and gives
   its error at each altitude.

Writes gas_coupling_ppld_alt.csv (per window and term: eta and s2 coefficients with the z0 term, rms) and
gas_coupling_ppld_alt_eval.csv (error statistics per window, term, altitude and model).

    python fit_altitude.py [--n 20000]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coupling as cp  # noqa: E402
import fullrange as fr  # noqa: E402
import ppld  # noqa: E402

DATA_ALT = os.path.join(cp.DATA, "alt")
Z0 = [0.0, 1.5, 3.0, 4.5]
OUT_TABLE = os.path.join(HERE, "gas_coupling_ppld_alt.csv")
OUT_EVAL = os.path.join(HERE, "gas_coupling_ppld_alt_eval.csv")


def load(z0):
    lut = cp.load(os.path.join(DATA_ALT, f"z{z0:.1f}"))
    eff = cp.effective(lut)
    wl = eff["T"].wl.values
    eff["window"] = xr.DataArray(fr.window_of(wl), coords={"wl": wl}, dims="wl")
    a, _ = ppld.exponential_sum(eff["tg"])
    return eff, a


def model_t(eff, a, w, term, ce, cs, cz=(0., 0.), z0=0.):
    """Transmittance of a term in window w, PPLD coefficients (ce, cs) + altitude term cz * z0 (no clipping:
    the grids of m, aot, U are the same at every altitude)."""
    T, geo = eff["T"], eff["geo"]
    m = geo.m0 if term == "Ed" else geo.m
    eta = ppld.linear(ce, m, T.aot_ref, T.h2o, w) + cz[0] * z0
    s2 = np.maximum(ppld.linear(cs, m, T.aot_ref, T.h2o, w) + cz[1] * z0, ppld.S2_MIN)
    return ppld.transmittance(cp.window(a, w), m, eta, s2)


def error(eff, t, w, term):
    """Absolute error on the absorbing channels (Tg_dir < STRONG), as the fit samples."""
    T = eff["T"]
    true = cp.window(T[fr.TRUE[term]], w)
    t0 = cp.window(T.Tg_m0 if term == "Ed" else T.Tg_m, w)
    e = (t - true).where(t0 < cp.STRONG)
    if term != "Ed":
        e = e.where(eff["geo"].valid)
    return e


def stats(e):
    v = e.values[np.isfinite(e.values)]
    if v.size == 0:
        return dict(rms=np.nan, p99=np.nan, bias=np.nan, n=0)
    return dict(rms=float(np.sqrt(np.mean(v ** 2))), p99=float(np.percentile(np.abs(v), 99)),
                bias=float(v.mean()), n=int(v.size))


def fit_joint(data, w, term, n, seed=0):
    """eta, s2 linear in (m-2, aot-0.1, ln(U/2), z0), samples of all altitudes."""
    rng = np.random.default_rng(seed)
    parts = []
    for z0, (eff, a) in data.items():
        d = ppld._samples(eff, a, w, term, n // len(data), rng)
        d["z"] = np.full(len(d["T"]), z0)
        parts.append(d)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    h2o_term = w in cp.H2O_WINDOWS

    def unpack(p):
        ce = np.r_[p[0:3], p[3] if h2o_term else 0.]
        cs = np.r_[p[4:7], p[7] if h2o_term else 0.]
        return ce, cs, (p[8], p[9])

    def model(p):
        ce, cs, cz = unpack(p)
        eta = ppld.linear(ce, d["m"], d["aot"], d["h2o"], w) + cz[0] * d["z"]
        s2 = ppld.linear(cs, d["m"], d["aot"], d["h2o"], w) + cz[1] * d["z"]
        g = ppld.gamma_t(eta[:, None] * d["m"][:, None] * ppld.TAU_GRID[None, :], s2[:, None])
        return (d["a"] * g).sum(1)

    p0 = np.array([0.5 if term == "atm" else 1.03, 0, 0, 0, 0.3 if term == "atm" else 0.02, 0, 0, 0, 0, 0])
    res = least_squares(lambda p: model(p) - d["T"], p0, method="trf", x_scale="jac")
    ce, cs, cz = unpack(res.x)
    return ce, cs, cz, float(np.sqrt(np.mean(res.fun ** 2)))


def evaluate_table(path, data):
    """Error of an adopted table (rows of form ppld; ppld2 rows skipped) at each altitude, against the
    decoupled model: the reference that the subset fits of main() can only approximate (few channels per
    window in the set 'alt')."""
    t = pd.read_csv(path, comment="#")
    rows = []
    for _, r in t[t.form == "ppld"].iterrows():
        w, term = r.window, r.term
        if w not in fr.WINDOWS_FULL:
            continue
        ce, cs = r[["c0", "c1", "c2", "c3"]].values.astype(float), r[["s0", "s1", "s2", "s3"]].values.astype(float)
        for z0, (eff, a) in data.items():
            if cp.window(eff["T"].Tatm, w).sizes["wl"] == 0:
                continue
            t0 = cp.window(eff["T"].Tg_m0 if term == "Ed" else eff["T"].Tg_m, w)
            for name, x in (("table", model_t(eff, a, w, term, ce, cs)), ("decoupled", t0)):
                rows.append({"window": w, "term": term, "z0": z0, "model": name,
                             **stats(error(eff, x, w, term))})
    out = pd.DataFrame(rows)
    p = out[out.model == "table"].pivot_table(index=["window", "term"], columns="z0", values="rms") * 1e3
    print(f"rms (1e-3) of {os.path.basename(path)} per surface altitude (km):")
    print(p.round(2).to_string())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--table", help="only evaluate this adopted table at each altitude (e.g. "
                                    "gas_coupling_ppld_full_v6.csv); writes <table>_alt_eval.csv")
    args = ap.parse_args()
    fr.use_full_windows()
    data = {z0: load(z0) for z0 in Z0}
    if args.table:
        out = evaluate_table(args.table, data)
        out.to_csv(os.path.splitext(args.table)[0] + "_alt_eval.csv", index=False, float_format="%.6g")
        return
    windows = [w for w in fr.WINDOWS_FULL if (data[0.0][0]["window"] == w).sum() > 0]
    rows, table = [], []
    for w in windows:
        for term in cp.TERMS:
            try:
                fits = {z0: ppld.fit_term(eff, a, w, term, n=args.n) for z0, (eff, a) in data.items()}
                ce, cs, cz, rms = fit_joint(data, w, term, args.n)
            except Exception as e:           # too few absorbing channels in the window
                print(f"{w} {term}: not fitted ({e})", flush=True)
                continue
            table.append({"window": w, "term": term, **{f"c{i}": v for i, v in enumerate(ce)},
                          "cz": cz[0], **{f"s{i}": v for i, v in enumerate(cs)}, "sz": cz[1], "rms": rms,
                          **{f"eta0_z{z0}": fits[z0][0][0] for z0 in Z0},
                          **{f"s20_z{z0}": fits[z0][1][0] for z0 in Z0}})
            ce0, cs0 = fits[0.0][0], fits[0.0][1]
            for z0, (eff, a) in data.items():
                t0 = cp.window(eff["T"].Tg_m0 if term == "Ed" else eff["T"].Tg_m, w)
                cases = {"sea-level fit": model_t(eff, a, w, term, ce0, cs0),
                         "refit at z0": model_t(eff, a, w, term, fits[z0][0], fits[z0][1]),
                         "altitude term": model_t(eff, a, w, term, ce, cs, cz, z0),
                         "decoupled": t0}
                for name, t in cases.items():
                    rows.append({"window": w, "term": term, "z0": z0, "model": name,
                                 **stats(error(eff, t, w, term))})
            r = pd.DataFrame([x for x in rows if x["window"] == w and x["term"] == term])
            p = r.pivot(index="z0", columns="model", values="rms") * 1e3
            print(f"{w:9s} {term:3s} eta0 {' '.join(f'{fits[z][0][0]:.3f}' for z in Z0)}  cz {cz[0]:+.4f}/km "
                  f"| rms(1e-3) at 4.5 km: sea-level {p.loc[4.5, 'sea-level fit']:.2f}, "
                  f"alt term {p.loc[4.5, 'altitude term']:.2f}, refit {p.loc[4.5, 'refit at z0']:.2f}, "
                  f"decoupled {p.loc[4.5, 'decoupled']:.2f}", flush=True)
    pd.DataFrame(table).to_csv(OUT_TABLE, index=False, float_format="%.6g")
    pd.DataFrame(rows).to_csv(OUT_EVAL, index=False, float_format="%.6g")
    print(OUT_TABLE, OUT_EVAL)


if __name__ == "__main__":
    main()
