"""
comparison.py — systematic OPTRAM configuration sweep.
 
POST-REFACTOR HOME: workflows/optram/comparison.py
 
Efficiently sweeps the OPTRAM design space and reports, per config:
  - edge-fit RMSE (dry, wet)          [rOPTRAM-style edge diagnostic]
  - W-vs-WTD Pearson and Spearman     [validation]
  - n paired, keep_frac
so you SELECT the best config from evidence (correlation AND edge health), not
by hand-tuning.
 
Efficiency: the expensive gather+cache happens once per (region window,
timeframe) via scene_cache. The cheap knobs — VI, mask, veg-filter, edge fit,
buffers, tolerance — are swept over the CACHED raw scenes via derive(), so no
re-reading. OCM is precomputed at cache time.
 
Flexible: you pass lists for every axis; the harness takes the product. Region
sizes, buffers, tolerances, VIs, masks, edge fits, veg-filter on/off are all
caller-defined.
"""
 
from __future__ import annotations
import itertools
from typing import Optional, Callable
 
import numpy as np
import pandas as pd
 
from ..core.extent import Extent
from ..core.scene_cache import gather_and_cache
from ..trapezoid import FIT_FUNCS, optram_w
from .derive import derive_all, SceneArrays
 
 
# ---------------------------------------------------------------------------
# self-contained fit / extract / join for the NEW SceneArrays(.vi) + new edges
# (kept here so the comparison path doesn't depend on the old linear pipeline)
# ---------------------------------------------------------------------------
def _fit_edges(scenes, fit_fn, subsample=None, seed=0, **kw):
    vi = np.concatenate([s.vi.ravel() for s in scenes])
    st = np.concatenate([s.strv.ravel() for s in scenes])
    if subsample is not None:
        finite = np.isfinite(vi) & np.isfinite(st)
        idx = np.flatnonzero(finite)
        if idx.size > subsample:
            rng = np.random.default_rng(seed)
            pick = rng.choice(idx, size=subsample, replace=False)
            vi, st = vi[pick], st[pick]
    return fit_fn(vi, st, **kw)
 
 
def _rowcol(transform, xs, ys):
    a, b, c = transform.a, transform.b, transform.c
    d, e, f = transform.d, transform.e, transform.f
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    det = a * e - b * d
    col = (e * (xs - c) - b * (ys - f)) / det
    row = (-d * (xs - c) + a * (ys - f)) / det
    return np.floor(row).astype(int), np.floor(col).astype(int)
 
 
def _extract_wells(scenes, edges, wells, buffer_px):
    xs = wells.geometry.x.values; ys = wells.geometry.y.values
    ids = wells["well_id"].values
    rows = []
    for sc in scenes:
        W = optram_w(sc.vi, sc.strv, edges)
        rr, cc = _rowcol(sc.transform, xs, ys)
        H, Wd = sc.shape
        for i, wid in enumerate(ids):
            r, c = rr[i], cc[i]
            rec = {"well_id": wid, "date": pd.Timestamp(sc.date), "cloud": sc.cloud}
            for rad in buffer_px:
                name = "W_1px" if rad == 0 else f"W_{rad*10}m"
                r0, r1 = max(0, r - rad), min(H, r + rad + 1)
                c0, c1 = max(0, c - rad), min(Wd, c + rad + 1)
                if r0 >= r1 or c0 >= c1 or not (0 <= r < H and 0 <= c < Wd):
                    rec[name] = np.nan
                else:
                    block = W[r0:r1, c0:c1]
                    # all-NaN buffer (fully masked well on this date) -> NaN, no warning
                    if np.all(np.isnan(block)):
                        rec[name] = np.nan
                    else:
                        rec[name] = float(np.nanmean(block))
            rows.append(rec)
    return pd.DataFrame(rows)
 
 
def _join_wtd(w_ts, wtd, tolerance_days=2):
    w = w_ts.copy(); wt = wtd.copy()
    w["date"] = pd.to_datetime(w["date"]).astype("datetime64[ns]")
    wt["date"] = pd.to_datetime(wt["date"]).astype("datetime64[ns]")
    out = []
    tol = pd.Timedelta(days=tolerance_days)
    for wid, wgrp in w.sort_values("date").groupby("well_id"):
        wtg = wt[wt["well_id"] == wid].sort_values("date")
        if wtg.empty:
            wgrp["WTD"] = np.nan; out.append(wgrp); continue
        merged = pd.merge_asof(wgrp, wtg[["date", "WTD"]], on="date",
                               direction="nearest", tolerance=tol)
        out.append(merged)
    return pd.concat(out, ignore_index=True)
 
 
def _correlations(paired, buffer_cols):
    from scipy.stats import pearsonr, spearmanr
    rows = []
    for col in buffer_cols:
        d = paired.dropna(subset=["WTD", col])
        if len(d) < 5:
            rows.append((col, np.nan, np.nan, len(d))); continue
        rp = pearsonr(d["WTD"], d[col])[0]
        rs = spearmanr(d["WTD"], d[col])[0]
        rows.append((col, rp, rs, len(d)))
    return rows
 
 
def _vi_valid_frac(scenes) -> float:
    """Fraction of mask-kept pixels that also have a FINITE VI value.
    Flags VIs (e.g. EVI) that lose pixels to instability even where masking kept them."""
    total_kept = 0
    total_valid = 0
    for s in scenes:
        vi = s.vi
        # mask-kept pixels are the non-NaN entries of vi after derive already
        # NaN'd masked-out pixels; so "kept" here = finite vi within the scene
        finite = np.isfinite(vi)
        total_kept += vi.size          # all pixels considered
        total_valid += int(finite.sum())
    return total_valid / total_kept if total_kept else float("nan")
 
 
def _edges_valid(edges, vi_range=(0.0, 0.9), n=50) -> bool:
    """True if the wet edge lies ABOVE the dry edge across the VI range (a valid
    trapezoid). A crossed/inverted pair is flagged invalid — a config can still
    correlate with a broken trapezoid, so this guards against that."""
    from ..trapezoid import evaluate_edge
    xs = np.linspace(vi_range[0], vi_range[1], n)
    dry = evaluate_edge(edges.dry, edges.kind, xs)
    wet = evaluate_edge(edges.wet, edges.kind, xs)
    return bool(np.all(wet > dry))
 
 
def run_comparison(
        regional: Extent, local: Extent,
        start: str, end: str,
        wells, wtd,
        discover_fn: Callable, read_scene_fn: Callable, ocm_fn: Callable,
        tile: Optional[str] = None,
        max_cloud: float = 10.0,
        # sweep axes (lists):
        vis=("ndvi",),
        masks=("scl",),
        edge_fits=("linear",),
        veg_only_opts=(False,),
        swir_bands=("B11",),
        buffers=(0, 2, 3, 10),
        tolerances=(2,),
        # edge-fit params:
        n_bins: int = 50, dry_pct: float = 5.0, wet_pct: float = 95.0,
        subsample: Optional[int] = None,
        cache_root: str = "/data/scratch/scene_cache",
        n_workers: int = 1,
        verbose: bool = True) -> pd.DataFrame:
    """
    Sweep the OPTRAM design space and return a tidy results DataFrame, one row per
    (vi, mask, veg_only, edge_fit, buffer, tolerance) with edge RMSE + correlations.
 
    The gather+cache runs ONCE per mask-input set for regional and local windows
    (raw bands + SCL + OCM are cached irrespective of VI/edge/buffer/tolerance).
    """
    buffer_cols = ["W_1px" if b == 0 else f"W_{b*10}m" for b in buffers]
 
    # 1. gather+cache the raw scenes ONCE for regional and local windows
    if verbose:
        print("== gathering + caching regional raw scenes ==")
    reg_raw = gather_and_cache(regional, start, end, read_scene_fn, discover_fn,
                               ocm_fn=ocm_fn, tile=tile, max_cloud=max_cloud,
                               compute_ocm=True,  # always cache OCM so any mask works off the cache
                               cache_root=cache_root, n_workers=n_workers,
                               verbose=verbose)
    if verbose:
        print("== gathering + caching local raw scenes ==")
    loc_raw = gather_and_cache(local, start, end, read_scene_fn, discover_fn,
                               ocm_fn=ocm_fn, tile=tile, max_cloud=max_cloud,
                               compute_ocm=True,  # always cache OCM so any mask works off the cache
                               cache_root=cache_root, n_workers=n_workers,
                               verbose=verbose)
    if not reg_raw or not loc_raw:
        print("no scenes gathered"); return pd.DataFrame()
 
    results = []
    # provenance: region sizes (km) for the metrics table
    from ..core.scene_cache import _extent_half_km
    reg_km = round(_extent_half_km(regional), 2)
    loc_km = round(_extent_half_km(local), 2)
 
    # 2. sweep the derive-level knobs (vi, mask, veg_only, swir_band)
    for vi, mask, veg_only, swir_band in itertools.product(
            vis, masks, veg_only_opts, swir_bands):
        if verbose:
            print(f"-- derive vi={vi} mask={mask} veg_only={veg_only} swir={swir_band} --")
        try:
            reg_scenes = derive_all(reg_raw, vi=vi, mask=mask, veg_only=veg_only,
                                    swir_band=swir_band)
            loc_scenes = derive_all(loc_raw, vi=vi, mask=mask, veg_only=veg_only,
                                    swir_band=swir_band)
        except Exception as e:
            print(f"   derive failed: {e}"); continue
        if not reg_scenes or not loc_scenes:
            continue
 
        # provenance metrics (computed once per vi/mask/veg_only)
        reg_keep = float(np.mean([s.keep_frac for s in reg_scenes]))
        loc_keep = float(np.mean([s.keep_frac for s in loc_scenes]))
        reg_vi_valid = _vi_valid_frac(reg_scenes)
        loc_vi_valid = _vi_valid_frac(loc_scenes)
 
        # 3. sweep edge-fit types (each fits on the pooled regional scenes)
        for edge_fit in edge_fits:
            fit_fn = FIT_FUNCS[edge_fit]
            try:
                edges = _fit_edges(
                    reg_scenes, fit_fn=fit_fn, subsample=subsample,
                    n_bins=n_bins, vi_range=(0.0, 0.9),
                    dry_pct=dry_pct, wet_pct=wet_pct, vi_name=vi,
                )
            except Exception as e:
                print(f"   edge fit {edge_fit} failed: {e}"); continue
 
            edges_ok = _edges_valid(edges)
 
            # 4. extract W at wells (all buffers at once), then sweep tolerance
            w_ts = _extract_wells(loc_scenes, edges, wells, tuple(buffers))
            for tol in tolerances:
                paired = _join_wtd(w_ts, wtd, tolerance_days=tol)
                for (col, rp, rs, n) in _correlations(paired, buffer_cols):
                    results.append({
                        "vi": vi, "mask": mask, "veg_only": veg_only,
                        "swir_band": swir_band,
                        "edge_fit": edge_fit, "buffer": col, "tolerance": tol,
                        "pearson": rp, "spearman": rs, "n": n,
                        # edge diagnostics (from the REGIONAL fit)
                        "rmse_dry": edges.rmse_dry, "rmse_wet": edges.rmse_wet,
                        "edges_valid": edges_ok,
                        "wet_eq": edges.equation("wet"),
                        "dry_eq": edges.equation("dry"),
                        # provenance + retention
                        "regional_km": reg_km, "local_km": loc_km,
                        "reg_keep_frac": reg_keep, "loc_keep_frac": loc_keep,
                        "reg_vi_valid_frac": reg_vi_valid,
                        "loc_vi_valid_frac": loc_vi_valid,
                    })
 
        # free this iteration's derived arrays before the next VI/mask/veg combo
        del reg_scenes, loc_scenes
 
    # free the raw stacks before returning (caller may loop many regions)
    del reg_raw, loc_raw
    import gc as _gc
    _gc.collect()
 
    df = pd.DataFrame(results)
    if not df.empty:
        # rank by |spearman| (validation) as the primary criterion
        df["abs_spearman"] = df["spearman"].abs()
        df = df.sort_values("abs_spearman", ascending=False).reset_index(drop=True)
    return df
 
 
# ---------------------------------------------------------------------------
# run ONE config end-to-end and RETURN the paired data (for plotting a chosen
# config's time series / feature space). Uses the same cache + new pipeline.
# ---------------------------------------------------------------------------
def run_single_config(regional: Extent, local: Extent,
                      start: str, end: str,
                      wells, wtd,
                      discover_fn: Callable, read_scene_fn: Callable,
                      ocm_fn: Callable,
                      vi: str = "ndvi", mask: str = "scl",
                      veg_only: bool = False, edge_fit: str = "linear",
                      buffers=(0, 2, 10, 50),
                      tolerance: int = 2,
                      tile: Optional[str] = None, max_cloud: float = 10.0,
                      n_bins: int = 50, dry_pct: float = 5.0, wet_pct: float = 95.0,
                      subsample: Optional[int] = None,
                      swir_band: str = "B11",
                      n_workers: int = 1,
                      cache_root: str = "/data/scratch/scene_cache"):
    """
    Run ONE OPTRAM config (regional-fit / local-extract) and return everything
    needed to plot it:
 
        paired  : DataFrame [well_id, date, W_1px, W_20m, ..., WTD]  (for time series)
        edges   : the fitted OptramEdges                              (for feature space)
        reg_scenes, loc_scenes : derived SceneArrays                  (for scatter plots)
 
    This mirrors what run_comparison does internally for a single cell, but RETURNS
    the paired data (the sweep only returns correlations). Use it to produce the
    intermediate/publication time series for a chosen config.
    """
    # gather+cache (hit if already cached by the sweep — fast)
    reg_raw = gather_and_cache(regional, start, end, read_scene_fn, discover_fn,
                               ocm_fn=ocm_fn, tile=tile, max_cloud=max_cloud,
                               compute_ocm=True,  # always cache OCM so any mask works off the cache
                               cache_root=cache_root, n_workers=n_workers, verbose=False)
    loc_raw = gather_and_cache(local, start, end, read_scene_fn, discover_fn,
                               ocm_fn=ocm_fn, tile=tile, max_cloud=max_cloud,
                               compute_ocm=True,  # always cache OCM so any mask works off the cache
                               cache_root=cache_root, n_workers=n_workers, verbose=False)
    if not reg_raw or not loc_raw:
        return None, None, [], []
 
    reg_scenes = derive_all(reg_raw, vi=vi, mask=mask, veg_only=veg_only, swir_band=swir_band)
    loc_scenes = derive_all(loc_raw, vi=vi, mask=mask, veg_only=veg_only, swir_band=swir_band)
 
    edges = _fit_edges(reg_scenes, fit_fn=FIT_FUNCS[edge_fit], subsample=subsample,
                       n_bins=n_bins, vi_range=(0.0, 0.9),
                       dry_pct=dry_pct, wet_pct=wet_pct, vi_name=vi)
 
    w_ts = _extract_wells(loc_scenes, edges, wells, tuple(buffers))
    paired = _join_wtd(w_ts, wtd, tolerance_days=tolerance)
 
    n_paired = int(paired["WTD"].notna().sum())
    print(f"config: {vi}/{mask}/{edge_fit}/veg_only={veg_only} | "
          f"{len(loc_scenes)} scenes | {n_paired} paired (±{tolerance}d)")
    print(f"edges ({edge_fit}): {edges.equation('dry')} | {edges.equation('wet')}")
    return paired, edges, reg_scenes, loc_scenes