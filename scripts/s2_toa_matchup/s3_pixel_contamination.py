"""Contamination of 300 m (Sentinel-3 OLCI-like) pixels by the platform of a RadCalNet water site, from the Sentinel-2
L1C windows of ``roi_selection.py extract`` (20 m pixels, +/- 1.5 km around the site).

The 20 m TOA reflectance of each clear scene (glint angle > 30 deg) is averaged into 300 m blocks (15 x 15 pixels: the
OLCI full-resolution pixel without its point spread function), for every offset of the 300 m grid relative to the
platform (step 60 m, 25 offsets), since the OLCI grid is not aligned with it. Per scene and offset, the far field
is the median of the blocks whose centre is 900-1500 m from the platform, and the statistics compared to it are:

- ``platform pixel``: the block that contains the centre of the detected structure;
- ``3x3 median``: median of the 3 x 3 blocks centred on the block of the AERONET-OC coordinates (the statistic of
  the OLCI matchups);
- ``3x3 without platform``: same, without the blocks that contain a structure pixel dilated by 100 m (one to four
  blocks, depending on the offset);
- ``5x5 ring``: median of the 16 blocks of the 5 x 5 window outside its central 3 x 3.

Printed: median over the scenes and offsets of (statistic - far field), in 1e-3 of reflectance and in % of the far
field, at 490, 665 and 865 nm; also the 90th percentile of the platform-pixel anomaly (offsets with the platform
in the middle of a block). Written to ``/data/radcalnet/studies/roi_selection/<code>_s3_pixel_contamination.csv``.

Usage: python s3_pixel_contamination.py VEIT CORO GABU
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roi_selection import ODIR, load_window  # noqa: E402

BLOCK = 15          # 300 m / 20 m
STEP = 3            # offset step of the 300 m grid (pixels: 60 m)
WLS = (490, 665, 865)
BUFFER = 100.       # m, dilation of the structure pixels for '3x3 without platform'


def structures(code):
    s = pd.read_csv(os.path.join(ODIR, f'{code}_structures.csv'), comment='#')
    return s.x_m.values, s.y_m.values


def analyse(code):
    ds = load_window(code)
    ds = ds.isel(scene=np.flatnonzero((ds.glint_angle > 30).values))
    x, y = ds.x.values, ds.y.values
    sx, sy = structures(code)
    cx, cy = sx.mean(), sy.mean()
    b = ds.bands.sel(wl=list(WLS)).where(ds.clear).values            # scene, wl, y, x
    X, Y = np.meshgrid(x, y)
    near = np.zeros(X.shape, bool)
    for px, py in zip(sx, sy):
        near |= np.hypot(X - px, Y - py) <= BUFFER
    ix0, iy0 = int(np.abs(x - cx).argmin()), int(np.abs(y - cy).argmin())   # pixel of the platform centre
    jx0, jy0 = int(np.abs(x).argmin()), int(np.abs(y).argmin())             # pixel of the AERONET-OC coordinates
    rows = []
    warnings.simplefilter('ignore', RuntimeWarning)
    for ox in range(0, BLOCK, STEP):
        for oy in range(0, BLOCK, STEP):
            # 300 m grid: block edges such that the platform pixel is at position (ox, oy) within its block
            x0, y0 = (ix0 - ox) % BLOCK, (iy0 - oy) % BLOCK
            nbx, nby = (len(x) - x0) // BLOCK, (len(y) - y0) // BLOCK
            sub = b[:, :, y0:y0 + nby * BLOCK, x0:x0 + nbx * BLOCK]
            blk = sub.reshape(sub.shape[0], sub.shape[1], nby, BLOCK, nbx, BLOCK)
            valid = np.isfinite(blk).mean((3, 5))                          # clear fraction per block
            mean = np.nanmean(blk, axis=(3, 5))
            mean[valid < 0.9] = np.nan                                     # partly cloudy block: not used
            nb = near[y0:y0 + nby * BLOCK, x0:x0 + nbx * BLOCK].reshape(nby, BLOCK, nbx, BLOCK).any((1, 3))
            bx = x[x0:x0 + nbx * BLOCK].reshape(nbx, BLOCK).mean(1)
            by = y[y0:y0 + nby * BLOCK].reshape(nby, BLOCK).mean(1)
            BX, BY = np.meshgrid(bx, by)
            r = np.hypot(BX - cx, BY - cy)
            ff = np.nanmedian(mean[:, :, (r >= 900) & (r <= 1500)], axis=-1)
            kp = ((iy0 - y0) // BLOCK, (ix0 - x0) // BLOCK)                  # block of the platform
            ka = ((jy0 - y0) // BLOCK, (jx0 - x0) // BLOCK)                  # block of the AERONET-OC coordinates
            win3 = (slice(ka[0] - 1, ka[0] + 2), slice(ka[1] - 1, ka[1] + 2))
            win5 = (slice(ka[0] - 2, ka[0] + 3), slice(ka[1] - 2, ka[1] + 3))
            m3 = mean[:, :, win3[0], win3[1]].reshape(*mean.shape[:2], 9)
            keep3 = ~nb[win3[0], win3[1]].ravel()
            ring = np.ones((5, 5), bool)
            ring[1:4, 1:4] = False
            m5 = mean[:, :, win5[0], win5[1]][:, :, ring]
            stats = {'platform pixel': mean[:, :, kp[0], kp[1]],
                     '3x3 median': np.nanmedian(m3, -1),
                     '3x3 without platform': np.nanmedian(m3[:, :, keep3], -1),
                     '5x5 ring': np.nanmedian(m5, -1)}
            for name, v in stats.items():
                for j, w in enumerate(WLS):
                    d = v[:, j] - ff[:, j]
                    ok = np.isfinite(d)
                    rows.append(pd.DataFrame({'stat': name, 'wl': w, 'ox': ox, 'oy': oy, 'scene': np.flatnonzero(ok),
                                              'diff': d[ok], 'rel': 100 * d[ok] / ff[ok, j],
                                              'n_excluded': int((~keep3).sum())}))
    out = pd.concat(rows)
    out['code'] = code
    return out


def summary(out):
    g = out.groupby(['code', 'stat', 'wl'], sort=False)
    s = pd.DataFrame({'median_1e3': 1e3 * g['diff'].median(), 'p90_1e3': 1e3 * g['diff'].quantile(0.9),
                      'median_%': g['rel'].median(), 'p90_%': g['rel'].quantile(0.9),
                      'n': g.size()})
    return s.round(3)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for code in sys.argv[1:]:
        out = analyse(code)
        s = summary(out)
        print(s.to_string())
        excl = out.drop_duplicates(['ox', 'oy']).n_excluded
        print(f'{code}: blocks without platform in the 3x3 window: {9 - excl.max()}-{9 - excl.min()} of 9; '
              f'{out.scene.nunique()} scenes\n')
        s.to_csv(os.path.join(ODIR, f'{code}_s3_pixel_contamination.csv'))
