#!/usr/bin/env python3
"""
plot_vsv_tectonic.py — Vsv/xi depth slices with ocean mask, coastline, AND
GSWA tectonic overlay. Reuses the masking/ocean helpers from plot_depth_slice.py
so the grey ocean + coastline match the other figures.

  python3 plot_vsv_tectonic.py --fvs Fvs.iter.2.Z.npz --depths 10 20 30 40 \
      --field vsv --overlay outlines --major --smooth --out fig.png
"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# repo layout: basemap/ (wa_basemap) and repo root (config) beside plotting/
for _p in (os.path.join(_HERE, '..', 'basemap'), os.path.join(_HERE, '..')):
    if os.path.abspath(_p) not in map(os.path.abspath, sys.path):
        sys.path.insert(1, os.path.abspath(_p))
# Reuse the proven helpers (ocean/coastline/WA-mask/smoothing)
from plot_depth_slice import (_make_ax, _add_states_ocean, _mask_wa_points,
                              _plot_smooth, _plot_scatter, _cmap, _at_depth,
                              _HAS_CARTOPY)
from wa_basemap import (add_tectonic_outlines, add_tectonic_background,
                        add_crustal_boundaries, boundaries_legend)
from deposits import add_deposit_args, overlay_deposits   # shared mineral-deposit overlay
try:
    import cartopy.crs as ccrs
except ImportError:
    pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fvs', required=True)
    ap.add_argument('--depths', nargs='+', type=float, default=[10,20,30,45],
                    help='depths (km); any number (grid auto-sizes). 45 not 40, which sits '
                         'on the Moho artefact')
    ap.add_argument('--field', default='vsv', choices=['vsv','vsv_true','xi','vpvs'],
                    help="vsv = the Fvs 'Vsv' array (Viso in xi/ZT models); "
                         "vsv_true = Viso/sqrt((2+Xi^2)/3) (xi models only); xi; vpvs")
    ap.add_argument('--mode', default='abs', choices=['abs', 'rel'],
                    help='abs = absolute value; rel = dln (%%) vs the mean of the plotted '
                         'nodes at each depth (the footprint mean with --footprint)')
    ap.add_argument('--ref-domain', default=None,
                    help='rel: dln vs this tectonic domain\'s mean at each depth (e.g. yilgarn, '
                         'basemap/domains.csv) instead of the plotted nodes\' mean')
    ap.add_argument('--tect-npz', default=None, help='override the tectonic-units npz (domains)')
    ap.add_argument('--clim-rel', type=float, default=None,
                    help='rel colour limit +/- %% (default 6 for Vs, 4 for xi, 3 for Vp/Vs)')
    ap.add_argument('--overlay', default='boundaries',
                    choices=['boundaries', 'outlines', 'both', 'filled', 'none'],
                    help='boundaries = GSWA major crustal boundaries (default); outlines = 10M '
                         'tectonic-unit outlines; both; filled = coloured domains; none')
    ap.add_argument('--bnd-npz', default=None, help='override the crustal-boundaries npz')
    ap.add_argument('--major', action='store_true')
    ap.add_argument('--smooth', action='store_true')
    ap.add_argument('--interp', default='rbf')
    ap.add_argument('--npts', type=int, default=200)
    ap.add_argument('--sigma', type=float, default=1.25)
    ap.add_argument('--ncolors', type=int, default=32)
    ap.add_argument('--abs-cmap', dest='abs_cmap', default=None,
                    help="absolute-field colormap override: a cmapx.mat path ($CMAPX), 'Spectral', "
                         "or any matplotlib name (default: the field's convention)")
    ap.add_argument('--rel-cmap', dest='rel_cmap', default='RdBu',
                    help='variation (dln) colormap: RdBu (default) or Spectral etc. (blue = +)')
    ap.add_argument('--dln-skip', dest='dln_skip', type=float, default=0.0,
                    help='drop the central FRAC each side of 0 in the variation colormap '
                         '(e.g. 0.10 trims Spectral pale yellow-green centre)')
    ap.add_argument('--coast-buffer', dest='coast_buffer', type=float, default=0.0,
                    help='keep the field this many km offshore past the coast (e.g. 15); 0 = at the coast')
    ap.add_argument('--clip-poly', dest='clip_poly', default=None,
                    help='clip the plotted field to this lon/lat polygon (e.g. a ginput_mask.py '
                         'mask_smoothed.txt); replaces the WA auto-clip and draws the boundary')
    ap.add_argument('--min-ndat', type=int, default=35)
    ap.add_argument('--max-dist', type=float, default=0.5)
    ap.add_argument('--out', default='vsv_tectonic.png')
    import footprint as _fpmod
    _fpmod.add_args(ap)
    add_deposit_args(ap)                       # --deposits / --greenstones / --deposit-dir
    ap.add_argument('--div-gap', type=float, default=0.20,
                    help='diverging colour maps skip +/- this band around white (0 = classic)')
    ap.add_argument('--div-white', type=float, default=0.5,
                    help='white band at the centre of diverging maps, in colour steps (default 0.5; 0 = none)')
    args = ap.parse_args()
    import plot_depth_slice as _pds
    _pds.DIV_GAP = args.div_gap
    _pds.DIV_WHITE = args.div_white

    d = np.load(args.fvs, allow_pickle=True)
    Lon, Lat, z = d['Lon'], d['Lat'], d['z']
    arr = {'vsv':'Vsv','vsv_true':'Vsv','xi':'Xi','vpvs':'Vpvs'}[args.field]
    if arr not in d.files:
        sys.exit(f"no '{arr}' array in {args.fvs}")
    if np.nanstd(d[arr]) <= 1e-4:
        sys.exit(f"{arr} is fixed at {np.nanmean(d[arr]):.4f} in this model - nothing to map"
                 + (" (use the ZT/xi Fvs for xi)" if args.field == 'xi' else ""))
    is_xi_model = 'Xi' in d.files and np.nanstd(d['Xi']) > 1e-4
    name = {'vsv': 'Viso' if is_xi_model else 'Vsv', 'vsv_true': 'Vsv',
            'xi': 'Xi', 'vpvs': 'Vp/Vs'}[args.field]
    clim_rel = args.clim_rel or {'vsv': 6.0, 'vsv_true': 6.0, 'xi': 4.0, 'vpvs': 3.0}[args.field]
    data = d[arr]
    if args.field == 'vsv_true':
        if not is_xi_model:
            sys.exit("vsv_true needs an xi (ZT) model; in a Z model the 'Vsv' array "
                     "already is Vsv - use --field vsv")
        # Voigt isotropic average: Viso^2 = (2 Vsv^2 + Vsh^2)/3 = Vsv^2 (2 + xi2)/3,
        # xi2 = (Vsh/Vsv)^2. For setup-3 the stored Xi IS xi2; else it is linear Vsh/Vsv.
        setup = int(np.ravel(d['setup'])[0]) if 'setup' in d.files else None
        xi2 = d['Xi'] if setup == 3 else d['Xi'] ** 2
        data = d['Vsv'] / np.sqrt((2.0 + xi2) / 3.0)
    # locked convention: abs velocity Spectral (warm=slow); xi RdBu around 1.0
    cmapname = {'vpvs': 'viridis', 'xi': 'RdBu', 'vsv': 'Spectral',
                'vsv_true': 'Spectral'}[args.field]

    clip_xy = None
    if args.clip_poly:
        clip_xy = np.loadtxt(args.clip_poly, comments='#', usecols=(0, 1))
        print(f"  clip-poly: {len(clip_xy)} vertices <- {os.path.basename(args.clip_poly)}")
    _offshore = args.coast_buffer > 0 or clip_xy is not None   # show field over ocean

    wa = _mask_wa_points(Lon, Lat)
    Lon_wa, Lat_wa = Lon[wa], Lat[wa]
    ndat_wa = d['Ndat'][wa].astype(float) if 'Ndat' in d else None
    if args.min_ndat>0 and ndat_wa is not None:
        sm = ndat_wa >= args.min_ndat
    else:
        sm = np.ones(wa.sum(), dtype=bool)
    fp = _fpmod.from_args(args)
    if fp is not None:                       # selection: nodes inside the footprint mask
        inside = fp.contains(Lon_wa, Lat_wa)
        sm &= inside
        print('  ' + fp.describe(inside))
    Lon_sm, Lat_sm = Lon_wa[sm], Lat_wa[sm]

    dom_nodes, refname = None, 'mean at each depth'
    if args.ref_domain and args.mode == 'rel':
        from domains import Domains
        D = Domains(args.tect_npz)
        dom_nodes = D.node_mask(d, args.ref_domain, args.min_ndat)
        if not dom_nodes.any():
            sys.exit(f"no model nodes in domain '{args.ref_domain}'")
        refname = f"{D[args.ref_domain]['label']} mean at each depth"
        print(f"  dln reference: {refname} ({dom_nodes.sum()} nodes)")
    tr = ccrs.PlateCarree() if _HAS_CARTOPY else None
    ndep = len(args.depths)                               # grid sized to however many depths
    ncol = 1 if ndep == 1 else 2 if ndep <= 4 else 3 if ndep <= 12 else 4
    nrow = int(np.ceil(ndep / ncol))
    fig = plt.figure(figsize=(7.5 * ncol, 7.5 * nrow))
    fig.suptitle(f"{os.path.basename(args.fvs).replace('.npz','')} — "
                 + (f"dln{name} (%, vs {refname})" if args.mode == 'rel' else name),
                 fontsize=13, fontweight='bold')
    mx, top, bot, gx, gy = 0.04, 0.955, 0.03, 0.02, 0.035   # panel grid in figure coords
    pw = (1.0 - 2 * mx - (ncol - 1) * gx) / ncol
    ph = ((top - bot) - (nrow - 1) * gy) / nrow
    rects = [[mx + c * (pw + gx), top - (r + 1) * ph - r * gy, pw, ph]
             for r in range(nrow) for c in range(ncol)]

    for rect, zt in zip(rects, args.depths):
        ax = _make_ax(fig, rect)   # cartopy GeoAxes with WA extent
        v = _at_depth(data, z, zt)
        v_wa = v[wa]; v_sm = v_wa[sm]
        if args.mode == 'rel':                 # dln vs the plotted nodes' (or domain) mean
            ref = np.nanmean(v[dom_nodes]) if dom_nodes is not None else np.nanmean(v_sm)
            v_wa = (v_wa / ref - 1.0) * 100.0; v_sm = (v_sm / ref - 1.0) * 100.0
            vmin, vmax = -clim_rel, clim_rel
            if args.dln_skip and args.dln_skip > 0:        # Spectral etc. with the pale centre trimmed
                from matplotlib.colors import ListedColormap
                _b = matplotlib.colormaps[args.rel_cmap]
                _nd = args.ncolors; _h = _nd // 2
                cmap = ListedColormap(np.vstack([
                    _b(np.linspace(0.0, 0.5 - args.dln_skip, _h)),
                    _b(np.linspace(0.5 + args.dln_skip, 1.0, _nd - _h))]), name='dln_skip')
            else:
                cmap = _cmap(args.rel_cmap, args.ncolors)
        elif args.field=='xi':
            vmin,vmax = 0.85, 1.15
            cmap = _cmap(cmapname, args.ncolors)
        else:
            med,std = np.nanmedian(v_sm), np.nanstd(v_sm)
            vmin,vmax = med-args.sigma*std, med+args.sigma*std
            cmap = _cmap(args.abs_cmap or cmapname, args.ncolors)

        # Optional filled tectonic UNDER the velocity
        if args.overlay=='filled':
            add_tectonic_background(ax, alpha=0.30, zorder=1,
                                    transform=tr, major_only=args.major)

        if args.smooth:
            im, *_ = _plot_smooth(ax, Lon_sm, Lat_sm, v_sm, cmap, vmin, vmax,
                                  method=args.interp, npts=args.npts,
                                  all_lon=Lon_wa, all_lat=Lat_wa,
                                  ndat=ndat_wa, ndat_min=args.min_ndat,
                                  max_dist=args.max_dist,
                                  wa_buffer_km=args.coast_buffer, clip_xy=clip_xy,
                                  zorder=5.5 if _offshore else 2)
        else:
            Ls, As, Vs = (Lon_sm, Lat_sm, v_sm) if fp is not None else (Lon_wa, Lat_wa, v_wa)
            im = _plot_scatter(ax, Ls, As, Vs, cmap, vmin, vmax, s=120)

        if clip_xy is not None:                 # draw the hand-drawn mask boundary
            _pk = dict(transform=tr) if _HAS_CARTOPY else {}
            ax.plot(clip_xy[:, 0], clip_xy[:, 1], 'r-', lw=0.8, zorder=8, **_pk)
        # Ocean mask + coastline ON TOP of velocity (grey ocean hides offshore).
        # With --coast-buffer / --clip-poly, drop the ocean under the field (z=1) so it shows.
        _add_states_ocean(ax, ocean_z=1 if _offshore else 5)
        # Tectonic OUTLINES on top (between velocity and ocean-edge)
        if args.overlay in ('outlines', 'both'):
            add_tectonic_outlines(ax, lw=0.4, alpha=0.65 if args.overlay == 'outlines' else 0.35,
                                  zorder=6, transform=tr, major_only=args.major)
        if args.overlay in ('boundaries', 'both'):
            bpath = add_crustal_boundaries(ax, args.bnd_npz, transform=tr)
            if zt == args.depths[0]:
                boundaries_legend(ax, loc='lower left', fontsize=6)

        # shared mineral-deposit / greenstone overlay, on top of the velocity field
        overlay_deposits(ax, args, transform=tr)

        if fp is not None:
            fp.focus(ax, tr, veil_alpha=args.footprint_veil, zoom=not args.no_footprint_zoom)
        ax.set_title(f'z={zt:.0f} km', fontsize=10)
        if args.mode == 'rel':
            cblab = f'dln{name} (%)'
        else:
            cblab = name + (' (km/s)' if args.field in ('vsv', 'vsv_true') else '')
        if fp is not None:
            _fpmod.inset_colorbar(ax, im, cblab, extend='both')
        else:
            plt.colorbar(im, ax=ax, shrink=0.78, label=cblab, extend='both')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print('Saved:', args.out)

if __name__ == '__main__':
    main()
