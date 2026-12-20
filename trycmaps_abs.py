#!/usr/bin/env python3
"""Throwaway: render ONE section's ABSOLUTE Vsv panel with candidate colormaps stacked,
so HY can pick. Features the real MATLAB cmapx.mat ($CMAPX). Reuses plot_xsection.

Run from the repo root on d204403 (after `source env_stage6.sh`):
    python3 trycmaps_abs.py $A/v4/Fvs.v4.iter.2.Z.npz L3
Optional: 2nd arg = section label (default L3), 3rd arg = output png.
Fixed scale 3.4-4.6 km/s, 20 colours; slow = warm, fast = cool.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, 'plotting'))
sys.path.insert(0, os.path.join(_ROOT, 'basemap'))
import plot_xsection as px

_argv = sys.argv[1:]
NCOL = 20
for _f in ('--ncolors', '--abs-ncolors', '-n'):      # optional colour-count flag, anywhere
    if _f in _argv:
        _i = _argv.index(_f); NCOL = int(_argv[_i + 1]); del _argv[_i:_i + 2]
MODEL = _argv[0] if len(_argv) > 0 else os.path.join(os.environ.get('A', '.'),
                                                     'v4/Fvs.v4.iter.2.Z.npz')
LABEL = _argv[1] if len(_argv) > 1 else 'L3'
SECF = 'data/sections/l3456.txt'
OUT = _argv[2] if len(_argv) > 2 else f'figures/v4_trycmaps/{LABEL}_abs_cmaps.png'
VMIN, VMAX = 3.4, 4.6

CMAPX = os.environ.get('CMAPX')
SPECS = []
if CMAPX and os.path.isfile(CMAPX):
    SPECS.append((CMAPX, 'cmapx.mat  (real MATLAB file, $CMAPX)'))
else:
    print("note: $CMAPX not set / not found - skipping the real cmapx.mat panel")
SPECS += [
    ('cmapx',                 'cmapx  (built-in approximation)'),
    ('Spectral',              'Spectral'),
    ('__spectral_absskip__',  'Spectral + abs-skip (orange->green, no pale yellow)'),
    ('jet_r',                 'jet_r  (flipped MATLAB jet)'),
    ('turbo_r',               'turbo_r'),
]

# --- section + sample ---
d = px._load_fvs(MODEL, 'model')
lat1 = lon1 = lat2 = lon2 = None
for line in open(SECF):
    p = line.split()
    if len(p) >= 5 and p[4] == LABEL:
        lat1, lon1, lat2, lon2 = map(float, p[:4]); break
if lat1 is None:
    sys.exit(f"section {LABEL} not found in {SECF}")
plat, plon, dist = px._great_circle_path(lat1, lon1, lat2, lon2, 0.08)
vsv_p = px._sample_profile(d['Lon'], d['Lat'], d['Vsv'], plon, plat)
z = d['z']
Dm, Zm = np.meshgrid(dist, z, indexing='ij')
Zv = np.ma.array(vsv_p, mask=~np.isfinite(vsv_p))


def build_abs(name):
    if name == '__spectral_absskip__':
        old = getattr(px, 'ABS_SKIP', None)
        px.ABS_SKIP = (0.36, 0.70)
        cm = px._cmap('Spectral', NCOL)
        px.ABS_SKIP = old
        return cm
    return px._cmap(name, NCOL)                   # handles .mat path, cmapx, matplotlib names


lv = np.linspace(VMIN, VMAX, NCOL + 1)
fig, axes = plt.subplots(len(SPECS), 1, figsize=(12, 1.9 * len(SPECS)), squeeze=False)
for ax, (name, lab) in zip(axes[:, 0], SPECS):
    im = ax.contourf(Dm, Zm, Zv, levels=lv, cmap=build_abs(name), extend='both', antialiased=True)
    ax.set_ylim(60, 0); ax.set_xlim(0, dist[-1]); ax.set_ylabel('Depth')
    _flag = name if not name.startswith('__') else "Spectral  (+ --abs-skip 0.36 0.70)"
    ax.set_title(f"--abs-cmap {_flag}   | {lab}", loc='left', fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, pad=0.01, fraction=0.025).set_label('Vsv (km/s)')
axes[-1, 0].set_xlabel('Distance along profile (km)')
fig.suptitle(f"{LABEL} absolute Vsv colormap trial  ({VMIN}-{VMAX} km/s, {NCOL} colours)",
             fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.99))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=120)
print("Saved:", OUT)
