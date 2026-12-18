# source <repo>/env_stage6.sh
# Paths for wa-geo-plotting runs on the stage-6 TransD models (see docs/CHEATSHEET.md).
#   d204403 : just source it (data under /workspace).
#   elsewhere (basin, mantle, laptop): unpack the bundle from tools/pack_data.sh, then
#             export WA_DATA=~/wa_data ; source <repo>/env_stage6.sh
export WGP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ -n "$WA_DATA" ]; then                        # portable bundle (laptop/basin/mantle)
    export A=$WA_DATA                             # ASDF.processing root (v3c models hang off here)
    export ST=$WA_DATA/stage6
    export V3B=$WA_DATA/v3b
    export MOHO=$WA_DATA/moho/AR23-moho-hmp.txt
    export WA_DERIVED=$WA_DATA/derived            # read by config.py
    export WA_STATIONS=$WA_DATA/stations/stations_v2.txt
    export WA_FOOTPRINT_DIR=$WA_DATA/footprint
    export CCP=$WA_DATA/CCP                       # CCP Moho .mat (+ cube if bundled with --ccp)
    export CMAPX=$WA_DATA/cmapx.mat               # MATLAB Vsv colormap
    export HK=$WA_DATA/stations/HK.final.2026.merged.txt     # per-station Vp/Vs (--vpvs-track)
    export DEPDIR=$WA_DATA/deposits               # gold/greenstone .mat (--deposit-dir)
    [ -d $WA_DATA/cartopy_data ] && export CARTOPY_DATA_DIR=$WA_DATA/cartopy_data
else                                              # d204403 (data under /workspace, /data/25)
    export A=/workspace/WA.Array/Year.3/noise.processing/ASDF.processing
    export ST=$A/stage6
    export V3B=$A/v3b
    export MOHO=/workspace/Others.data/AusMoho2023/AR23-moho-hmp.txt
    export WA_DERIVED=${WA_DERIVED:-/workspace/shape.files/derived}
    export CCP=/workspace/CCP/CCP.WA.Array.2027.phase.3
    export CMAPX=/data/25/yuan/mfiles/mat/cmapx.mat
    export HK=$WGP/data/stations/HK.final.2026.merged.txt
    export DEPDIR=$WGP/data/deposits
fi
# recent v3c / CCP-Moho models + Moho pick (derive from $A / $CCP so both machines match)
export XI4=$A/v3c/Fvs.v3c.ccpmoho.iter.4.ZT.npz            # final xi (ZT)
export COMB=$A/v3c/v2v3comb/Fvs.v3c.v2v3comb.ccpmoho.iter.1.Z.npz   # v2v3 combined Vsv (.Z)
export SMOO=$A/v3c/smoomoho/Fvs.v3c.ccpmoho.smoomoho.iter.4.ZT.npz  # smooth-xi (ZT)
export FINAL=$CCP/Moho.picked/moho_ccp_refined.final.mat  # CCP refined Moho (red line / --moho-grid)
# v4 (statewide, patched 2889 nodes; SW/NW inland gaps filled; 2026-12-18). setup 4 -> col2 true Vsv;
# xi=1 and Vp/Vs ~1.75 frozen this iteration (no xi panel on the Vsv iters). Built --with-posterior,
# so the npz carries Vsv_err[n,161] (sigma from the posterior; use only for a map error-panel).
# Fvs npz = Average/posterior-MEAN -> maps / depth-slices / plan-view / crustal averages. For 1-D
# profiles & cross-sections use the POSTERIOR (Posterior.out.<tag> or the .h5 Posterior group:
# density P(Vsv|z) + median + credible band), not mean +/- sigma. Index by lon/lat, never i,j.
export V4=$A/v4
export FVSV4=$V4/Fvs.v4.iter.1.Z.npz               # v4 iter-1 cold Vsv (mean); iter-2 warm -> $V4/Fvs.v4.iter.2.Z.npz
export FVSV4_H5=$V4/v4.iter.1.Z.h5                  # standard archive: Average + data_bestd + Posterior (raw) + rj-MCMC diagnostics
export WA_MOHO=$MOHO
export WA_TECTONICS_NPZ=$WA_DERIVED/wa_tectonics.npz
export WA_BOUNDARIES_NPZ=$WA_DERIVED/wa_crustal_boundaries.npz
[ -e $WA_BOUNDARIES_NPZ ] || export WA_BOUNDARIES_NPZ=$WGP/data/wa_crustal_boundaries.npz  # copy in the repo
export FIG=${FIG:-$ST/figures}                    # one sub-folder per model: $FIG/iter8, ...

# models (Fvs npz)
export FVS2=$ST/Fvs.iter.2.Z.npz                  # Rayleigh Vsv, with Moho (Vp/Vs fixed 1.73)
export FVS8=$ST/Fvs.iter.8.ZT.npz                 # radial anisotropy: Vsv pinned to iter2, xi inverted
export FVS10=$ST/Fvs.iter.10.Z.npz                # Vsv, no Moho
export FVS11=$ST/Fvs.iter.11.Z.npz                # setup 4: Vsv + Vp/Vs, Rayleigh only; band80, provisional
export FVS12=$ST/Fvs.iter.12.ZT.npz               # Viso + xi (ZT); scripts derive Vsv = Viso/sqrt((2+xi^2)/3)
# v3 (band120, 25 km, 1682 nodes, SW core only): current model = iter2.sm (16 Oct 2026),
# warm Vsv-only (setup 4) iteration from the smooth, kink-free REF; supersedes FVS11 and the
# first v3 runs Fvs.v3.iter.1/2.Z.npz (AK135 REF, crustal kinks). Depth 0-80 km.
export V3=$(dirname $ST)/v3
export FVSV3=$V3/Fvs.v3.iter.2.sm.Z.npz            # set every time: an old exported value no longer sticks

# surface-wave maps (v3b band120 iter-2): $V3B/{Z,T}/{group,phase}_v_tomo/TransD.region.*.npz
# coverage mask: footprint npz key 'density' (config.FOOTPRINT_NPZ)

# inputs
export XS=$ST/figures/xsections/sections.txt      # NS1-7 / EW1-7 (picked 8 Oct 2026; .bak.* = older lists)

# legacy names used by older commands
export OUT=$ST
export SEC=$XS
export FVS_Z=$FVS2
export FVS_ZT=$FVS8

for f in $FVS2 $FVS8 $FVS10 $FVS11 $FVS12 $FVSV3 $XS $MOHO $WA_TECTONICS_NPZ $WA_BOUNDARIES_NPZ; do
    [ -e "$f" ] || echo "env_stage6: missing $f"
done
cd $WGP
