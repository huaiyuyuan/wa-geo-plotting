#!/usr/bin/env python3
"""Interactively trace a plotting-mask boundary by clicking (ginput), smooth it, preview the
depth slice clipped to the smoothed mask, and save the boundary as a lon/lat polygon
(the --clip-poly format the maps already read).

RUN ON A MACHINE WITH A DISPLAY (needs an interactive matplotlib backend, not Agg):
    python3 ginput_mask.py $A/v4/Fvs.v4.iter.2.Z.npz --depth 15 --cmap $CMAPX
  Left-click = add vertex, right-click = undo last, middle-click or Enter = finish.

Output:
  mask_smoothed.txt   smoothed boundary, 'lon lat' per line  -> use as --clip-poly FILE
  mask_preview.png    the slice clipped to the smoothed mask
"""
import os
import sys
import argparse
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, 'plotting'))
sys.path.insert(0, os.path.join(_ROOT, 'basemap'))
# Import helpers FIRST: plot_depth_slice calls matplotlib.use('Agg') on import, which would
# clobber the interactive backend ginput needs. Switch back afterwards, exactly as
# plot_xsection --ginput does (WebAgg = in-browser fallback, needs no X server -> good for WSL).
from plot_depth_slice import _at_depth, _interp_to_grid, _cmap, _load_wa
import plot_depth_slice as pds
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath

WEBAGG = False
_BK_ERRS = []
for _bk in ['TkAgg', 'QtAgg', 'Qt5Agg', 'GTK3Agg']:
    try:
        plt.switch_backend(_bk)
        break
    except Exception as _e:
        _BK_ERRS.append(f"{_bk}: {str(_e).splitlines()[0]}")
else:
    try:
        plt.switch_backend('WebAgg')
        WEBAGG = True
    except Exception as _e:
        _BK_ERRS.append(f"WebAgg: {str(_e).splitlines()[0]}")


def _isfloat(x):
    try:
        float(x); return True
    except ValueError:
        return False


def _load_stations(path):
    """Return (lon, lat) from a station file: CSV with Latitude/Longitude headers, or whitespace
    text with the two numeric columns in either order and an optional leading name column
    (e.g. 'AI41 -28.1 115.1'). WA lon is positive ~110-132, lat negative."""
    with open(path) as f:
        head = f.readline()
    if ',' in head and ('atitude' in head.lower() or 'ongitude' in head.lower()):
        rows = np.genfromtxt(path, delimiter=',', names=True)
        nm = {n.lower(): n for n in rows.dtype.names}
        latc = next(nm[k] for k in nm if k.startswith('lat'))
        lonc = next(nm[k] for k in nm if k.startswith('lon'))
        return np.asarray(rows[lonc], float), np.asarray(rows[latc], float)
    A, B = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            nums = [float(x) for x in line.split() if _isfloat(x)]   # skip a name column
            if len(nums) >= 2:
                A.append(nums[0]); B.append(nums[1])
    A, B = np.array(A), np.array(B)
    if np.nanmedian(A) < 0 and np.nanmedian(B) > 0:     # A = lat, B = lon
        return B, A
    return A, B                                          # A = lon, B = lat


def chaikin(P, iters=3):
    """Corner-cutting smoothing of a CLOSED polygon (robust, scale-free)."""
    P = np.asarray(P, float)
    for _ in range(max(0, iters)):
        Q = []
        n = len(P)
        for i in range(n):
            p0, p1 = P[i], P[(i + 1) % n]
            Q.append(0.75 * p0 + 0.25 * p1)
            Q.append(0.25 * p0 + 0.75 * p1)
        P = np.array(Q)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', help='Fvs npz, e.g. $A/v4/Fvs.v4.iter.2.Z.npz')
    ap.add_argument('--field', default='Vsv')
    ap.add_argument('--depth', type=float, default=15.0, help='backdrop depth (km) to trace against')
    ap.add_argument('--cmap', default=os.environ.get('CMAPX', 'Spectral'),
                    help='backdrop colormap (a cmapx.mat path, Spectral, ...)')
    ap.add_argument('--ncolors', type=int, default=32)
    ap.add_argument('--npts', type=int, default=200, help='interp grid resolution')
    ap.add_argument('--iters', type=int, default=3, help='Chaikin smoothing passes (more = smoother)')
    ap.add_argument('--vlim', nargs=2, type=float, default=None)
    ap.add_argument('--out-poly', default='mask_smoothed.txt')
    ap.add_argument('--out-png', default='mask_preview.png')
    ap.add_argument('--stations', default=os.environ.get('WA_STATIONS'),
                    help='station file (CSV Lat/Lon or two-col text); default $WA_STATIONS')
    ap.add_argument('--prev-mask', dest='prev_mask', default=None,
                    help='previous mask/clip polygon (lon lat) to show as a reference line')
    ap.add_argument('--sections', default=None,
                    help='section list (lat1 lon1 lat2 lon2 label) to overlay as reference lines')
    a = ap.parse_args()

    print(f"DISPLAY={os.environ.get('DISPLAY', '') or '(not set)'}")
    if plt.get_backend().lower() == 'agg':
        sys.exit("no interactive matplotlib backend:\n    " + "\n    ".join(_BK_ERRS) +
                 "\n  Fix: run where a display reaches this shell, OR install a GUI toolkit "
                 "(conda install -c conda-forge pyqt), OR install tornado for the in-browser "
                 "picker (conda install tornado) — no X server needed.")
    print(f"picker backend: {plt.get_backend()}")
    if WEBAGG:
        print("No window system — the map opens in a WEB BROWSER: open the URL printed below,\n"
              "click inside the map to place vertices, press Enter when done.")

    d = np.load(a.model, allow_pickle=True)
    Lon, Lat, z = d['Lon'], d['Lat'], d['z']
    val = _at_depth(d[a.field], z, a.depth)
    GLON, GLAT, GVAL = _interp_to_grid(Lon, Lat, val, a.npts, method='rbf')
    cmap = _cmap(a.cmap, a.ncolors)
    vmin, vmax = a.vlim if a.vlim else np.nanpercentile(val, [2, 98])
    aspect = 1.0 / np.cos(np.deg2rad(np.nanmean(Lat)))

    def draw_refs(ax):
        _load_wa()
        if pds._WA_POLY is not None:
            geoms = pds._WA_POLY.geoms if hasattr(pds._WA_POLY, 'geoms') else [pds._WA_POLY]
            for g in geoms:
                xx, yy = g.exterior.xy
                ax.plot(xx, yy, 'k', lw=0.7, zorder=5)
        try:                                   # crustal boundaries for reference, if present
            bnd = np.load(os.path.join(_ROOT, 'data', 'wa_crustal_boundaries.npz'), allow_pickle=True)
            for ln in bnd['lines']:
                ln = np.asarray(ln)
                ax.plot(ln[:, 0], ln[:, 1], color='0.35', lw=0.4, zorder=5)
        except Exception:
            pass
        if a.sections:                         # profile/section lines
            try:
                for line in open(a.sections):
                    p = line.split()
                    if not line.startswith('#') and len(p) >= 4:
                        la1, lo1, la2, lo2 = map(float, p[:4])
                        ax.plot([lo1, lo2], [la1, la2], 'b-', lw=1.0, zorder=7)
            except Exception as e:
                print(f"  (sections skipped: {e})")
        if a.prev_mask:                        # previous mask boundary as a reference line
            try:
                pm = np.loadtxt(a.prev_mask, comments='#', usecols=(0, 1))
                ax.plot(pm[:, 0], pm[:, 1], 'm--', lw=1.4, zorder=7, label='previous mask')
            except Exception as e:
                print(f"  (prev-mask skipped: {e})")
        if a.stations:                         # station markers (white fill + black edge = pops on rainbow)
            try:
                slon, slat = _load_stations(a.stations)
                ax.scatter(slon, slat, s=24, marker='v', facecolor='white', edgecolor='k',
                           linewidths=0.9, zorder=9, label=f'stations ({len(slon)})')
                print(f"  stations: {len(slon)} from {os.path.basename(a.stations)}")
            except Exception as e:
                print(f"  (stations skipped: {e})")
        _h, _l = ax.get_legend_handles_labels()
        if _h:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.85)

    fig, ax = plt.subplots(figsize=(10, 11))
    pm = ax.pcolormesh(GLON, GLAT, GVAL, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto', zorder=1)
    ax.scatter(Lon, Lat, s=3, c='k', alpha=0.25, zorder=4)
    draw_refs(ax)
    ax.set_aspect(aspect)
    ax.set_xlabel('lon'); ax.set_ylabel('lat')
    plt.colorbar(pm, ax=ax, label=f"{a.field} z={a.depth:g} km")
    ax.set_title("Trace the mask boundary:  L-click add   R-click undo   middle/Enter finish")
    plt.tight_layout(); plt.draw()

    print("Left-click to add vertices, right-click to undo, middle-click or Enter to finish.")
    clicks = plt.ginput(n=-1, timeout=0, mouse_add=1, mouse_pop=3, mouse_stop=2)
    if len(clicks) < 4:
        sys.exit("need at least 4 vertices")
    pts = np.array(clicks)

    sm = chaikin(pts, a.iters)
    sm = np.vstack([sm, sm[0]])                # close the ring
    np.savetxt(a.out_poly, sm, fmt='%.5f',
               header='lon lat  (smoothed plotting mask; use as --clip-poly FILE)')
    print(f"saved {len(sm)} smoothed vertices -> {a.out_poly}")

    inside = MPath(sm).contains_points(np.column_stack([GLON.ravel(), GLAT.ravel()])).reshape(GLON.shape)
    GC = GVAL.copy(); GC[~inside] = np.nan
    ax.clear()
    pm = ax.pcolormesh(GLON, GLAT, GC, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto', zorder=1)
    ax.plot(pts[:, 0], pts[:, 1], 'r.', ms=5, zorder=6)             # your clicks
    ax.plot(sm[:, 0], sm[:, 1], 'r-', lw=1.6, zorder=6)            # smoothed boundary
    draw_refs(ax)
    ax.set_aspect(aspect)
    plt.colorbar(pm, ax=ax, label=f"{a.field} z={a.depth:g} km")
    ax.set_title(f"{a.field} z={a.depth:g} km clipped to smoothed mask  ({a.out_poly})")
    plt.tight_layout(); fig.savefig(a.out_png, dpi=130)
    print(f"preview -> {a.out_png}")
    plt.show()


if __name__ == '__main__':
    main()
