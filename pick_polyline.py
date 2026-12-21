#!/usr/bin/env python3
"""Pick a CURVED cross-section line with MANY vertices (e.g. the Perth Basin margin) by
clicking, and save it to a polylines npz (short/lon/lat) plus its endpoints to a sections
file. Run once per line; re-run with a new --label to append more.

    python3 pick_polyline.py $A/v4/Fvs.v4.iter.2.Z.npz --label WEST --depth 15 --cmap $CMAPX \
        --ref-polylines $FIG/profiles/profiles.latlon.phases.1.2.3.polylines.npz \
        --stations data/stations/stations_v2.txt

Left-click each vertex along the line (as many as you like), right-click to undo, Enter to
finish (middle-click also finishes). Saved to --out-poly (default data/sections/default.polylines.npz)
and --out-sections (default data/sections/default.txt).
"""
import os
import sys
import argparse
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, 'plotting'))
sys.path.insert(0, os.path.join(_ROOT, 'basemap'))
from plot_depth_slice import _at_depth, _interp_to_grid, _cmap, _load_wa   # noqa: E402
import plot_depth_slice as pds                                              # noqa: E402
try:
    from ginput_mask import _load_stations                                 # reuse robust loader
except Exception:
    _load_stations = None
import matplotlib.pyplot as plt                                            # noqa: E402

WEBAGG = False
_BK_ERRS = []
for _bk in ['TkAgg', 'QtAgg', 'Qt5Agg', 'GTK3Agg']:                        # restore interactive backend
    try:
        plt.switch_backend(_bk); break
    except Exception as _e:
        _BK_ERRS.append(f"{_bk}: {str(_e).splitlines()[0]}")
else:
    try:
        plt.switch_backend('WebAgg'); WEBAGG = True
    except Exception as _e:
        _BK_ERRS.append(f"WebAgg: {str(_e).splitlines()[0]}")


def _save_polyline(path, label, lon, lat):
    short, lons, lats = [], [], []
    if os.path.isfile(path):
        z = np.load(path, allow_pickle=True)
        short, lons, lats = list(z['short']), list(z['lon']), list(z['lat'])
    if label in short:                       # replace a same-label line
        i = short.index(label); lons[i], lats[i] = lon, lat
    else:
        short.append(label); lons.append(lon); lats.append(lat)
    np.savez(path, short=np.array(short, dtype=object),
             lon=np.array(lons, dtype=object), lat=np.array(lats, dtype=object))
    return len(short)


def _append_section(path, label, lon, lat):
    rows = []
    if os.path.isfile(path):
        for ln in open(path):
            if ln.startswith('#') or not ln.strip():
                continue
            p = ln.split()
            if len(p) >= 5 and p[4] == label:    # drop a same-label row, we re-add it
                continue
            rows.append(ln.rstrip())
    rows.append(f"{lat[0]:.4f} {lon[0]:.4f} {lat[-1]:.4f} {lon[-1]:.4f} {label}")
    with open(path, 'w') as f:
        f.write("# lat1 lon1 lat2 lon2 label\n")
        for r in rows:
            f.write(r + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--label', required=True, help='name for this line, e.g. WEST or AF')
    ap.add_argument('--field', default='Vsv')
    ap.add_argument('--depth', type=float, default=15.0)
    ap.add_argument('--cmap', default=os.environ.get('CMAPX', 'Spectral'))
    ap.add_argument('--ncolors', type=int, default=32)
    ap.add_argument('--npts', type=int, default=200)
    ap.add_argument('--vlim', nargs=2, type=float, default=None)
    ap.add_argument('--stations', default=os.environ.get('WA_STATIONS'))
    ap.add_argument('--ref-polylines', dest='ref_polylines', default=None,
                    help='existing polylines npz to show dashed for reference')
    ap.add_argument('--sections', default=None, help='straight section list to show for reference')
    ap.add_argument('--out-poly', default='data/sections/default.polylines.npz')
    ap.add_argument('--out-sections', default='data/sections/default.txt')
    a = ap.parse_args()

    if plt.get_backend().lower() == 'agg':
        sys.exit("no interactive backend:\n  " + "\n  ".join(_BK_ERRS) +
                 "\n  install one (conda install -c conda-forge pyqt) or tornado for the browser picker.")

    d = np.load(a.model, allow_pickle=True)
    Lon, Lat, z = d['Lon'], d['Lat'], d['z']
    val = _at_depth(d[a.field], z, a.depth)
    GLON, GLAT, GVAL = _interp_to_grid(Lon, Lat, val, a.npts, method='rbf')
    cmap = _cmap(a.cmap, a.ncolors)
    vmin, vmax = a.vlim if a.vlim else np.nanpercentile(val, [2, 98])

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.pcolormesh(GLON, GLAT, GVAL, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto', zorder=1)
    _load_wa()
    if pds._WA_POLY is not None:
        for g in (pds._WA_POLY.geoms if hasattr(pds._WA_POLY, 'geoms') else [pds._WA_POLY]):
            xx, yy = g.exterior.xy
            ax.plot(xx, yy, 'k', lw=0.7, zorder=5)
    try:
        bnd = np.load(os.path.join(_ROOT, 'data', 'wa_crustal_boundaries.npz'), allow_pickle=True)
        for ln in bnd['lines']:
            ln = np.asarray(ln)
            ax.plot(ln[:, 0], ln[:, 1], color='0.35', lw=0.4, zorder=5)
    except Exception:
        pass
    if a.sections:
        for line in open(a.sections):
            p = line.split()
            if not line.startswith('#') and len(p) >= 4:
                la1, lo1, la2, lo2 = map(float, p[:4])
                ax.plot([lo1, lo2], [la1, la2], '--', color='0.5', lw=1.0, zorder=6)
    if a.ref_polylines and os.path.isfile(a.ref_polylines):
        zp = np.load(a.ref_polylines, allow_pickle=True)
        for i in range(len(zp['short'])):
            ax.plot(np.asarray(zp['lon'][i], float), np.asarray(zp['lat'][i], float),
                    '--', color='0.55', lw=1.3, zorder=6)
            ax.text(float(zp['lon'][i][0]), float(zp['lat'][i][0]), str(zp['short'][i]),
                    fontsize=7, color='0.55', zorder=6)
    if a.stations and _load_stations:
        try:
            slon, slat = _load_stations(a.stations)
            ax.scatter(slon, slat, s=20, marker='v', facecolor='white', edgecolor='k',
                       linewidths=0.7, zorder=8)
        except Exception as e:
            print(f"  (stations skipped: {e})")
    ax.set_aspect(1.0 / np.cos(np.deg2rad(np.nanmean(Lat))))
    ax.set_xlabel('lon'); ax.set_ylabel('lat')
    ax.set_title(f"Pick '{a.label}': L-click each vertex, R-click undo, Enter/middle finish")
    plt.tight_layout(); plt.draw()

    print(f"Click vertices along '{a.label}' (as many as you like); Enter when done.")
    clicks = plt.ginput(n=-1, timeout=0, mouse_add=1, mouse_pop=3, mouse_stop=2)
    if len(clicks) < 2:
        sys.exit("need at least 2 vertices")
    pts = np.array(clicks)
    lon, lat = pts[:, 0], pts[:, 1]
    os.makedirs(os.path.dirname(a.out_poly) or '.', exist_ok=True)
    nlines = _save_polyline(a.out_poly, a.label, lon, lat)
    _append_section(a.out_sections, a.label, lon, lat)
    print(f"saved '{a.label}' ({len(lon)} vertices) -> {a.out_poly} ({nlines} lines total)")
    print(f"endpoints appended -> {a.out_sections}")


if __name__ == '__main__':
    main()
