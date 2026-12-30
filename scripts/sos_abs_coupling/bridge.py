"""Check of the new runs against set v2 at the common points. Usage: bridge.py NEW_DIR"""
import sys, numpy as np, xarray as xr
new, old, ok = sys.argv[1], '/data/sos_abs_coupling/v2', True
for f in ('noabs', 'abs', 'tgdir_noabs', 'tgdir_abs'):
    a, b = xr.open_dataset(f'{new}/{f}.nc'), xr.open_dataset(f'{old}/{f}.nc')
    a, b = (x.assign_coords(wl=np.round(x.wl.values * 1e3, 2)) for x in (a, b))
    v = 'flux_dir_down' if f.startswith('tg') else 'I_up'
    a, b = a[v], b[v]
    if 'vza' in a.dims:
        a, b = a.sel(vza=a.vza <= 60), b.sel(vza=b.vza <= 60)
    wl = np.intersect1d(a.wl, b.wl)
    a = a.sel(wl=wl); b = b.sel(wl=wl)
    kw = {d: a[d].values for d in a.dims if d not in ('wl',)}
    b = b.sel(kw, method='nearest', tolerance=1e-2).assign_coords({d: a[d] for d in kw})
    r = 100 * (a / b - 1)
    d = [x for x in r.dims if x != 'wl']
    print(f"{f:12s} new/v2 - 1 (%)  " + '  '.join(f"{w:g} nm: median {float(r.sel(wl=w).median()):+.3f}, max |{float(abs(r.sel(wl=w)).max()):.3f}|" for w in wl))
