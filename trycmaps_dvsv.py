#!/usr/bin/env python3
"""Throwaway: render ONE section's dVsv panel with many candidate colormaps (and
centre-colour variants: white / light-yellow / light-green) stacked, so HY can pick.
Reuses plot_xsection's own sampling + colormap code.

Run from the repo root on d204403 (after `source env_stage6.sh`):
    python3 trycmaps_dvsv.py $A/v4/Fvs.v4.iter.2.Z.npz L3
Optional: 2nd arg = section label (default L3), 3rd arg = output png.
Yilgarn-ref dVsv, 15 colours (centre band on 0), depth-only smoothing (6,1), +/-6%.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, 'plotting'))
sys.path.insert(0, os.path.join(_ROOT, 'basemap'))
import plot_xsection as px
from domains import Domains

_argv = sys.argv[1:]
NCOL = 16
for _f in ('--ncolors', '--dln-ncolors', '-n'):      # optional colour-count flag, anywhere
    if _f in _argv:
        _i = _argv.index(_f); NCOL = int(_argv[_i + 1]); del _argv[_i:_i + 2]
MODEL = _argv[0] if len(_argv) > 0 else os.path.join(os.environ.get('A', '.'),
                                                     'v4/Fvs.v4.iter.2.Z.npz')
LABEL = _argv[1] if len(_argv) > 1 else 'L3'
SECF = 'data/sections/l3456.txt'
OUT = _argv[2] if len(_argv) > 2 else f'figures/v4_trycmaps/{LABEL}_dvsv_cmaps.png'

CLIM = 6.0
SMOOTH = (1.0, 6.0)                       # (horizontal axis0, vertical axis1) cells
_CUSTOM = ('RdBu', 'RdYlBu', 'rwb', 'rgb', 'cmapx', 'gmt_polar', 'gmt_polar_r', 'Spectral')

# NO forced white band. (base oriented blue=fast/red=slow, skip-fraction of the pale centre, label)
# skip 0 = the colormap's natural centre; skip>0 drops the central pale/white band so saturated
# red meets saturated blue with only a thin transition (diverging analog of --abs-skip).
SPECS = [
    ('seismic_r',  0.00, 'natural'),
    ('seismic_r',  0.12, 'skip pale centre'),
    ('RdBu',       0.00, 'natural'),
    ('RdBu',       0.12, 'skip pale centre'),
    ('coolwarm_r', 0.00, 'natural (muted centre)'),
    ('bwr_r',      0.12, 'skip pale centre'),
    ('rwb',         0.00, 'natural'),
    ('gmt_polar_r', 0.00, 'natural'),
    ('RdYlBu',      0.00, 'natural (yellow centre)'),
    ('Spectral',    0.00, 'natural'),
]

# --- model + Yilgarn ref ---
d = px._load_fvs(MODEL, 'model')
D = Domains(px._resolve_npz('TECTONICS_NPZ', 'wa_tectonics.npz', None))
dnode = {'Lon': d['Lon'], 'Lat': d['Lat']}
if 'Ndat' in d:
    dnode['Ndat'] = d['Ndat']
mask = D.node_mask(dnode, 'yilgarn')
ref = np.nanmean(d['Vsv'][mask], axis=0)
print(f"Yilgarn ref = {int(mask.sum())} nodes")

# --- section ---
lat1 = lon1 = lat2 = lon2 = None
for line in open(SECF):
    p = line.split()
    if len(p) >= 5 and p[4] == LABEL:
        lat1, lon1, lat2, lon2 = map(float, p[:4]); break
if lat1 is None:
    sys.exit(f"section {LABEL} not found in {SECF}")
plat, plon, dist = px._great_circle_path(lat1, lon1, lat2, lon2, 0.08)
vsv_p = px._sample_profile(d['Lon'], d['Lat'], d['Vsv'], plon, plat)
dln = px._nan_gauss((vsv_p - ref[None, :]) / ref[None, :] * 100.0, SMOOTH)
z = d['z']
Dm, Zm = np.meshgrid(dist, z, indexing='ij')
Zdln = np.ma.array(dln, mask=~np.isfinite(dln))


def build_cmap(base, skip):
    _route = ('RdBu', 'rwb', 'rgb', 'cmapx', 'gmt_polar', 'gmt_polar_r')  # others: matplotlib natural
    cm = px._cmap(base, 256) if base in _route else matplotlib.colormaps[base]
    if skip and skip > 0:                        # drop the central pale band (no white middle)
        half = NCOL // 2
        cols = np.vstack([cm(np.linspace(0.0, 0.5 - skip, half)),
                          cm(np.linspace(0.5 + skip, 1.0, NCOL - half))])
    else:
        cols = cm(np.linspace(0, 1, NCOL))
    return ListedColormap(cols, name=f'{base}_c')


lv = np.linspace(-CLIM, CLIM, NCOL + 1)
fig, axes = plt.subplots(len(SPECS), 1, figsize=(12, 1.7 * len(SPECS)), squeeze=False)
for ax, (base, skip, cname) in zip(axes[:, 0], SPECS):
    im = ax.contourf(Dm, Zm, Zdln, levels=lv, cmap=build_cmap(base, skip),
                     extend='both', antialiased=True)
    ax.set_ylim(60, 0); ax.set_xlim(0, dist[-1]); ax.set_ylabel('Depth')
    ax.set_title(f"--dvsv-cmap {base}   | {cname}", loc='left', fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, pad=0.01, fraction=0.025).set_label('dVsv (%)')
axes[-1, 0].set_xlabel('Distance along profile (km)')
fig.suptitle(f"{LABEL} dVsv colormap trial  (Yilgarn ref, {NCOL} colours, +/-{CLIM:.0f}%)",
             fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.99))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=120)
print("Saved:", OUT)
