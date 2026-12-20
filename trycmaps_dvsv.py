#!/usr/bin/env python3
"""Throwaway: render ONE section's dVsv panel with several candidate colormaps as
stacked panels, so HY can pick. Reuses plot_xsection's own sampling + colormap code.

Run from the repo root on d204403 (after `source env_stage6.sh`):
    python3 trycmaps_dvsv.py $A/v4/Fvs.v4.iter.2.Z.npz
Optional: 2nd arg = section label (default L3), 3rd arg = output png.
Matches the tuned look: Yilgarn-ref dVsv, 15 colours (white centred on 0),
depth-only smoothing (6,1), clim +-6%.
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
import plot_xsection as px                      # sets up config/basemap paths on import
from domains import Domains

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get('A', '.'),
                                                           'v4/Fvs.v4.iter.2.Z.npz')
LABEL = sys.argv[2] if len(sys.argv) > 2 else 'L3'
SECF = 'data/sections/l3456.txt'
OUT = sys.argv[3] if len(sys.argv) > 3 else f'figures/v4_trycmaps/{LABEL}_dvsv_cmaps.png'

NCOL = 15          # odd -> one white band lands exactly on 0
CLIM = 6.0
SMOOTH = (1.0, 6.0)  # (horizontal axis0, vertical axis1) grid cells = "VERT 6 HORIZ 1"

# candidate colormaps, each oriented so blue = fast (+dVsv), red = slow (-dVsv)
CMAPS = ['rwb', 'RdBu', 'seismic_r', 'coolwarm_r', 'bwr_r', 'gmt_polar']
_CUSTOM = ('RdBu', 'RdYlBu', 'rwb', 'rgb', 'cmapx', 'gmt_polar', 'gmt_polar_r', 'Spectral')

# --- load model + Yilgarn reference mean (per depth) ---
d = px._load_fvs(MODEL, 'model')
D = Domains(px._resolve_npz('TECTONICS_NPZ', 'wa_tectonics.npz', None))
dnode = {'Lon': d['Lon'], 'Lat': d['Lat']}
if 'Ndat' in d:
    dnode['Ndat'] = d['Ndat']
mask = D.node_mask(dnode, 'yilgarn')
ref = np.nanmean(d['Vsv'][mask], axis=0)
print(f"Yilgarn ref = {int(mask.sum())} nodes")

# --- section coords from the list ---
lat1 = lon1 = lat2 = lon2 = None
for line in open(SECF):
    p = line.split()
    if len(p) >= 5 and p[4] == LABEL:
        lat1, lon1, lat2, lon2 = map(float, p[:4])
        break
if lat1 is None:
    sys.exit(f"section {LABEL} not found in {SECF}")

plat, plon, dist = px._great_circle_path(lat1, lon1, lat2, lon2, 0.08)
vsv_p = px._sample_profile(d['Lon'], d['Lat'], d['Vsv'], plon, plat)
dln = (vsv_p - ref[None, :]) / ref[None, :] * 100.0
dln = px._nan_gauss(dln, SMOOTH)
z = d['z']
Dm, Zm = np.meshgrid(dist, z, indexing='ij')
Zdln = np.ma.array(dln, mask=~np.isfinite(dln))


def build_cmap(name):
    cm = px._cmap(name, NCOL) if name in _CUSTOM else matplotlib.colormaps[name].resampled(NCOL)
    rc = cm(np.linspace(0, 1, NCOL))
    c0 = max((NCOL - 1) // 2, 0)
    rc[c0:c0 + 1] = (1, 1, 1, 1)                 # whiten the single central band (on 0)
    return ListedColormap(rc, name=name + '_w')


fig, axes = plt.subplots(len(CMAPS), 1, figsize=(12, 2.0 * len(CMAPS)), squeeze=False)
lv = np.linspace(-CLIM, CLIM, NCOL + 1)
for ax, name in zip(axes[:, 0], CMAPS):
    im = ax.contourf(Dm, Zm, Zdln, levels=lv, cmap=build_cmap(name), extend='both', antialiased=True)
    ax.set_ylim(60, 0)
    ax.set_xlim(0, dist[-1])
    ax.set_ylabel('Depth (km)')
    ax.set_title(f"--dvsv-cmap {name}", loc='left', fontsize=10, fontweight='bold')
    cb = plt.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
    cb.set_label('dVsv (%)')
axes[-1, 0].set_xlabel('Distance along profile (km)')
fig.suptitle(f"{LABEL} dVsv colormap trial  (Yilgarn ref, {NCOL} colours, white on 0, +/-{CLIM:.0f}%)",
             fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.98))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=130)
print("Saved:", OUT)
