"""
plots.py — visualizations for OPTRAM comparison and feature space.
 
POST-REFACTOR HOME: workflows/optram/plots.py
 
Two families:
  1. Feature-space (trapezoid) — density-colored VI-STR scatter with fitted edges
     and the W equation, to SEE whether a config's trapezoid is physically sensible.
  2. Comparison-table plots — correlation heatmaps, region-size curves, RMSE-vs-
     correlation ("fits better != predicts better") from the sweep DataFrame.
 
Semantic edge colours (blue = WET/moist, red = DRY) are centralized below.
"""
 
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
 
from ..trapezoid import evaluate_edge
 
# --- semantic colours (intuitive: blue = wet, red = dry) -------------------
WET_COLOR = "#1f77b4"      # blue line
DRY_COLOR = "#d62728"      # red line
WET_PT_COLOR = "#33aaff"   # blue points
DRY_PT_COLOR = "#ff8855"   # orange points
 
 
# ---------------------------------------------------------------------------
# W equation as matplotlib mathtext, fully expanded per edge kind
# ---------------------------------------------------------------------------
def w_equation_mathtext(edges, expand_coeffs: bool = False) -> str:
    """
    W = (STR_dry - STR) / (STR_dry - STR_wet), expanded for the edge kind.
 
    expand_coeffs=False -> denominator pre-summarized (e.g. -1.228 + -0.454 VI)
    expand_coeffs=True  -> denominator as the differences it came from
                           (e.g. (0.120-1.348) + (0.860-1.314) VI) so the origin
                           of each number is visible.
    """
    d, w, k = edges.dry, edges.wet, edges.kind
 
    if k == "linear":
        num = rf"{d[0]:.3f} + {d[1]:.3f}\,VI - STR"
        if expand_coeffs:
            den = rf"({d[0]:.3f}-{w[0]:.3f}) + ({d[1]:.3f}-{w[1]:.3f})\,VI"
        else:
            den = rf"{d[0]-w[0]:.3f} + {d[1]-w[1]:.3f}\,VI"
        return rf"$W = \dfrac{{{num}}}{{{den}}}$"
 
    if k == "polynomial":
        num = rf"{d[0]:.3f} + {d[1]:.3f}\,VI + {d[2]:.3f}\,VI^2 - STR"
        if expand_coeffs:
            den = (rf"({d[0]:.3f}-{w[0]:.3f}) + ({d[1]:.3f}-{w[1]:.3f})\,VI "
                   rf"+ ({d[2]:.3f}-{w[2]:.3f})\,VI^2")
        else:
            den = (rf"{d[0]-w[0]:.3f} + {d[1]-w[1]:.3f}\,VI "
                   rf"+ {d[2]-w[2]:.3f}\,VI^2")
        return rf"$W = \dfrac{{{num}}}{{{den}}}$"
 
    if k == "exponential":
        num = rf"{d[0]:.3f}\,e^{{{d[1]:.3f} VI}} + {d[2]:.3f} - STR"
        den = (rf"({d[0]:.3f}\,e^{{{d[1]:.3f} VI}} + {d[2]:.3f}) - "
               rf"({w[0]:.3f}\,e^{{{w[1]:.3f} VI}} + {w[2]:.3f})")
        return rf"$W = \dfrac{{{num}}}{{{den}}}$"
 
    return r"$W = \dfrac{STR_{dry}-STR}{STR_{dry}-STR_{wet}}$"
 
 
# ---------------------------------------------------------------------------
# 1. feature-space trapezoid (density-colored) — publication layout
# ---------------------------------------------------------------------------
def feature_space(scenes, edges=None, ax=None, gridsize=120,
                  vi_name="VI", title=None, vi_range=(0.0, 0.9),
                  view_range=None, show_edge_points=True, show_equation=True,
                  expand_coeffs=False, n_bins=50, dry_pct=5.0, wet_pct=95.0,
                  cmap="magma", equation_loc="below", max_pixels=3_000_000):
    """
    Publication-quality density VI-STR hexbin with fitted edges + W equation.
 
    equation_loc : "below" places the W equation in a caption area under the axes
                   (no collision with data/legend, best for the long exponential);
                   "inside" puts it in the upper-left box (compact).
    view_range   : (xmin,xmax) display window; None auto-fits around the data mass.
    expand_coeffs: show denominator as coefficient-differences (didactic).
    max_pixels   : cap on total pixels used for the density plot. Over many years
                   the full pixel set is billions of values (tens of GB) — plotting
                   all of them OOMs and adds nothing visually. We sample per scene
                   and release each, so memory stays flat regardless of scene count.
    """
    # memory-safe pooling: sample each scene's finite pixels and release it, so
    # peak memory is ~max_pixels, not (n_scenes * scene_size). Concatenating all
    # scenes at full resolution over 11 years is a multi-GB OOM trap.
    rng = np.random.default_rng(0)
    per_scene = max(1000, int(max_pixels / max(1, len(scenes))))
    vi_parts, st_parts = [], []
    for s in scenes:
        v = s.vi.ravel(); t = s.strv.ravel()
        good = np.isfinite(v) & np.isfinite(t)
        idx = np.flatnonzero(good)
        if idx.size == 0:
            continue
        if idx.size > per_scene:
            idx = rng.choice(idx, size=per_scene, replace=False)
        vi_parts.append(v[idx].astype("float32"))
        st_parts.append(t[idx].astype("float32"))
    vi = np.concatenate(vi_parts) if vi_parts else np.array([], "float32")
    st = np.concatenate(st_parts) if st_parts else np.array([], "float32")
    del vi_parts, st_parts
 
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 6.6), dpi=130)
    else:
        fig = ax.figure
 
    if view_range is None:
        lo = min(0.0, float(np.percentile(vi, 1)))
        hi = float(np.percentile(vi, 99.5))
        view_range = (lo, hi)
    y_hi = float(np.percentile(st, 99))
 
    hb = ax.hexbin(vi, st, gridsize=gridsize, mincnt=1, bins="log",
                   cmap=cmap, extent=(view_range[0], view_range[1], 0, y_hi),
                   linewidths=0.0)
    cb = plt.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("pixel count (log scale, sampled)", fontsize=11)
 
    if show_edge_points:
        from ..trapezoid import _edge_points
        c, dv, wv = _edge_points(vi, st, n_bins, vi_range, dry_pct, wet_pct)
        ax.scatter(c, dv, s=18, c=DRY_PT_COLOR, edgecolor="k", lw=0.4, zorder=4,
                   label="dry edge points")
        ax.scatter(c, wv, s=18, c=WET_PT_COLOR, edgecolor="k", lw=0.4, zorder=4,
                   label="wet edge points")
 
    if edges is not None:
        xs = np.linspace(vi_range[0], vi_range[1], 200)
        ax.plot(xs, evaluate_edge(edges.dry, edges.kind, xs), "-",
                color=DRY_COLOR, lw=2.5, zorder=5, label="dry edge")
        ax.plot(xs, evaluate_edge(edges.wet, edges.kind, xs), "-",
                color=WET_COLOR, lw=2.5, zorder=5, label="wet edge")
 
    ax.set_xlim(view_range); ax.set_ylim(0, y_hi)
    ax.set_xlabel(vi_name.upper(), fontsize=12)
    ax.set_ylabel("STR", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    if title:
        ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.15, lw=0.5)
 
    if show_equation and edges is not None:
        eq = w_equation_mathtext(edges, expand_coeffs=expand_coeffs)
        if equation_loc == "below":
            fig.subplots_adjust(bottom=0.22)
            fig.text(0.5, 0.03, eq, ha="center", va="bottom", fontsize=12)
        else:
            ax.text(0.03, 0.97, eq, transform=ax.transAxes, ha="left", va="top",
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white",
                              alpha=0.85, ec="grey"))
    return ax
 
 
def reproduce_feature_space(regional, start, end, config,
                            discover_fn, read_scene_fn, ocm_fn,
                            tile="T33UUU", max_cloud=10,
                            n_bins=50, dry_pct=5.0, wet_pct=95.0,
                            subsample=2_000_000,
                            cache_root="/data/scratch/scene_cache",
                            **feature_space_kwargs):
    """
    JIT-from-cache: reproduce ONE config's feature space from a comparison-table
    row. Loads cached scenes (fast), derives + fits edges for exactly this config,
    plots. ALL display kwargs (view_range, show_equation, expand_coeffs,
    equation_loc, vi_range, ...) pass through to feature_space.
 
    subsample : total pixels used for edge-fitting (over MANY years the full pixel
                pool is billions of values / tens of GB — subsampling keeps memory
                bounded and does not change the percentile edges meaningfully).
                feature_space separately caps its own plotting pixels (max_pixels).
 
    config: dict/Series with keys vi, mask, veg_only, edge_fit.
    """
    import gc
    from ..core.scene_cache import gather_and_cache
    from .derive import derive_all
    from ..trapezoid import FIT_FUNCS
    from .comparison import _fit_edges
 
    raws = gather_and_cache(regional, start, end, read_scene_fn, discover_fn,
                            ocm_fn=ocm_fn, tile=tile, max_cloud=max_cloud,
                            cache_root=cache_root, verbose=False)
    scenes = derive_all(raws, vi=config["vi"], mask=config["mask"],
                        veg_only=bool(config["veg_only"]))
    del raws; gc.collect()                       # free the raw band stacks
    edges = _fit_edges(scenes, fit_fn=FIT_FUNCS[config["edge_fit"]],
                       subsample=subsample,
                       n_bins=n_bins, vi_range=(0.0, 0.9),
                       dry_pct=dry_pct, wet_pct=wet_pct, vi_name=config["vi"])
    title = (f"{config['vi']} | {config['mask']} | {config['edge_fit']}"
             f" | veg_only={config['veg_only']}")
    ax = feature_space(scenes, edges, vi_name=config["vi"], title=title,
                       n_bins=n_bins, dry_pct=dry_pct, wet_pct=wet_pct,
                       **feature_space_kwargs)
    return ax, edges, scenes
 
 
# ---------------------------------------------------------------------------
# 2. W-vs-WTD validation scatter (single config)
# ---------------------------------------------------------------------------
def w_vs_wtd(paired, w_col="W_20m", ax=None, title=None):
    from scipy.stats import pearsonr, spearmanr
    d = paired.dropna(subset=["WTD", w_col])
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), dpi=130)
    ax.scatter(d["WTD"], d[w_col], s=14, alpha=0.5)
    rp = pearsonr(d["WTD"], d[w_col])[0]
    rs = spearmanr(d["WTD"], d[w_col])[0]
    ax.set_xlabel("WTD (m below surface)  ->  drier")
    ax.set_ylabel(f"OPTRAM W ({w_col})  ->  wetter")
    ax.set_title(title or f"Pearson {rp:+.3f} | Spearman {rs:+.3f} | n={len(d)}")
    return ax
 
 
# ---------------------------------------------------------------------------
# 3. comparison-table plots
# ---------------------------------------------------------------------------
def correlation_heatmap(df, index="vi", columns="mask", value="spearman",
                        agg="max", buffer=None, ax=None):
    d = df.copy()
    if buffer is not None:
        d = d[d["buffer"] == buffer]
    d["metric"] = d[value].abs()
    piv = d.pivot_table(index=index, columns=columns, values="metric", aggfunc=agg)
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 2, 1.0 * piv.shape[0] + 2),
                             dpi=130)
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    mx = np.nanmax(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        color="white" if v < mx * 0.7 else "black")
    plt.colorbar(im, ax=ax, label=f"|{value}| ({agg})")
    ax.set_xlabel(columns); ax.set_ylabel(index)
    ax.set_title(f"|{value}| by {index} x {columns}"
                 + (f"  (buffer={buffer})" if buffer else ""))
    return ax
 
 
def rmse_vs_correlation(df, rmse_col="rmse_wet", corr_col="spearman", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5), dpi=130)
    for edge in df["edge_fit"].unique():
        d = df[df["edge_fit"] == edge]
        ax.scatter(d[rmse_col], d[corr_col].abs(), s=20, alpha=0.6, label=edge)
    ax.set_xlabel(f"edge-fit {rmse_col} (lower = better fit)")
    ax.set_ylabel(f"|{corr_col}| (higher = better prediction)")
    ax.set_title("edge-fit quality vs validation strength")
    ax.legend(title="edge fit")
    return ax
 
 
def region_size_curve(df, size_col="regional_km", corr_col="spearman",
                      buffer=None, ax=None):
    d = df.copy()
    if buffer is not None:
        d = d[d["buffer"] == buffer]
    g = d.groupby(size_col)[corr_col].apply(lambda s: s.abs().max())
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5), dpi=130)
    ax.plot(g.index, g.values, "o-")
    ax.set_xlabel("regional window half_km")
    ax.set_ylabel(f"best |{corr_col}|")
    ax.set_title("region size vs validation strength")
    return ax
 
 
# ---------------------------------------------------------------------------
# 4. publication-grade W-vs-WTD TIME SERIES
# ---------------------------------------------------------------------------
def wtd_timeseries(paired, w_col="W_20m", wells=None, mode="per_well",
                   ncols=2, invert_wtd=True, figsize=None, title=None,
                   w_label="OPTRAM W", wtd_label="WTD (m below surface)"):
    """
    Publication-grade time series of OPTRAM W vs WTD.
 
    mode:
      "per_well"  -> a small-multiples grid, one panel per well
      "aoi_mean"  -> a single panel of the across-well mean W and mean WTD
      "overlay"   -> all wells' W on one panel (lines), WTD mean on twin axis
 
    invert_wtd : invert the WTD axis so "up = wetter" on both axes (shallow WTD
                 and high W both point up), making co-movement visually obvious.
 
    Returns the matplotlib figure. Expects `paired` with columns
    [well_id, date, <w_col>, WTD].
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
 
    d = paired.dropna(subset=[w_col]).copy()
    d["date"] = pd.to_datetime(d["date"])
    well_ids = sorted(d["well_id"].unique()) if wells is None else \
        sorted(wells["well_id"].unique())
 
    def _panel(ax, sub, name):
        sub = sub.sort_values("date")
        l1, = ax.plot(sub["date"], sub[w_col], "o-", color=WET_COLOR, ms=3,
                      lw=1.2, label=w_label)
        ax.set_ylabel(w_label, color=WET_COLOR, fontsize=10)
        ax.tick_params(axis="y", labelcolor=WET_COLOR)
        ax.set_ylim(0, 1)
        ax2 = ax.twinx()
        l2, = ax2.plot(sub["date"], sub["WTD"], "s-", color=DRY_COLOR, ms=3,
                       lw=1.2, alpha=0.8, label=wtd_label)
        ax2.set_ylabel(wtd_label, color=DRY_COLOR, fontsize=10)
        ax2.tick_params(axis="y", labelcolor=DRY_COLOR)
        if invert_wtd:
            ax2.invert_yaxis()
        ax.set_title(name, fontsize=11)
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        return l1, l2
 
    if mode == "per_well":
        n = len(well_ids)
        nrows = int(np.ceil(n / ncols))
        figsize = figsize or (7 * ncols, 2.6 * nrows)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=130,
                                 squeeze=False)
        for i, wid in enumerate(well_ids):
            ax = axes[i // ncols][i % ncols]
            _panel(ax, d[d["well_id"] == wid], f"Well {wid}")
        # hide any empty panels
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)
        for ax in axes.ravel():
            for lab in ax.get_xticklabels():
                lab.set_rotation(45); lab.set_ha("right")
 
    elif mode == "aoi_mean":
        agg = d.groupby("date").agg(W=(w_col, "mean"), WTD=("WTD", "mean")).reset_index()
        agg = agg.rename(columns={"W": w_col})
        figsize = figsize or (12, 4.5)
        fig, ax = plt.subplots(figsize=figsize, dpi=130)
        _panel(ax, agg, title or "AOI-mean OPTRAM W vs WTD")
        for lab in ax.get_xticklabels():
            lab.set_rotation(45); lab.set_ha("right")
 
    elif mode == "overlay":
        figsize = figsize or (13, 5)
        fig, ax = plt.subplots(figsize=figsize, dpi=130)
        for wid in well_ids:
            sub = d[d["well_id"] == wid].sort_values("date")
            ax.plot(sub["date"], sub[w_col], "-", lw=0.9, alpha=0.6, label=wid)
        ax.set_ylabel(w_label, color=WET_COLOR); ax.set_ylim(0, 1)
        ax2 = ax.twinx()
        agg = d.groupby("date")["WTD"].mean().reset_index()
        ax2.plot(agg["date"], agg["WTD"], "s-", color=DRY_COLOR, ms=3,
                 lw=1.5, label="mean WTD")
        ax2.set_ylabel(wtd_label, color=DRY_COLOR)
        if invert_wtd:
            ax2.invert_yaxis()
        ax.legend(ncol=4, fontsize=8, title="well W")
        ax.set_title(title or "Per-well W (lines) vs mean WTD")
        for lab in ax.get_xticklabels():
            lab.set_rotation(45); lab.set_ha("right")
    else:
        raise ValueError("mode must be 'per_well', 'aoi_mean', or 'overlay'")
 
    fig.suptitle(title or "OPTRAM W vs Water Table Depth", fontsize=13, y=1.0)
    fig.tight_layout()
    return fig
 
 
def wtd_timeseries_full(paired, wtd_full, w_col="W_100m", wells=None,
                        invert_wtd=True, figsize=(14, 5), title=None,
                        w_label="OPTRAM W", wtd_label="WTD (m below surface)",
                        w_agg="mean"):
    """
    Publication figure showing the TRUE (quasi-daily) WTD record as a continuous
    line, with OPTRAM W overlaid as POINTS at the satellite acquisition dates.
 
    Unlike wtd_timeseries (which plots only the PAIRED points and thus subsamples
    WTD to satellite dates), this shows the full ground-truth hydrology plus where
    the satellite W samples fall on it — more honest and more informative.
 
    paired   : DataFrame [well_id, date, <w_col>, WTD] (W at satellite dates)
    wtd_full : the FULL WTD table [date, WTD, well_id] (all ~daily observations)
    w_agg    : how to reduce W across wells for the overlay ("mean" -> AOI-mean W).
 
    The WTD line is the across-well mean of the full record; W points are the
    across-well mean W at each satellite date.
    """
    import matplotlib.dates as mdates
    d = paired.dropna(subset=[w_col]).copy()
    d["date"] = pd.to_datetime(d["date"])
    wf = wtd_full.copy()
    wf["date"] = pd.to_datetime(wf["date"])
 
    # full WTD: across-well mean per day (the true continuous hydrology)
    wtd_mean = wf.groupby("date")["WTD"].mean().reset_index().sort_values("date")
    # W: across-well mean per satellite date
    w_mean = d.groupby("date")[w_col].agg(w_agg).reset_index().sort_values("date")
 
    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    # W as points (satellite samples)
    ax.plot(w_mean["date"], w_mean[w_col], "o", color=WET_COLOR, ms=4,
            label=f"{w_label} (satellite)")
    ax.set_ylabel(w_label, color=WET_COLOR); ax.set_ylim(0, 1)
    ax.tick_params(axis="y", labelcolor=WET_COLOR)
 
    # full WTD as a continuous line (the true ground truth)
    ax2 = ax.twinx()
    ax2.plot(wtd_mean["date"], wtd_mean["WTD"], "-", color=DRY_COLOR, lw=1.0,
             alpha=0.8, label=f"{wtd_label} (daily)")
    ax2.set_ylabel(wtd_label, color=DRY_COLOR)
    ax2.tick_params(axis="y", labelcolor=DRY_COLOR)
    if invert_wtd:
        ax2.invert_yaxis()
 
    ax.set_title(title or "OPTRAM W (satellite) over the continuous WTD record")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for lab in ax.get_xticklabels():
        lab.set_rotation(45); lab.set_ha("right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig
 
 
def wtd_timeseries_independent(paired, wtd_full, w_col="W_100m",
                               invert_wtd=True, figsize=(14, 5), title=None,
                               w_label="OPTRAM W", wtd_label="WTD (m below surface)",
                               w_agg="mean", connect_gaps=True,
                               w_ylim=(0, 1), w_ms=4, w_alpha=1.0,
                               xlim=None, gap_days=60):
    """
    Two INDEPENDENT time series, each at its OWN dates (neither subsampled to the
    other), both drawn as line+markers on a dual axis (WTD inverted):
 
      - WTD  : the full quasi-daily record (across-well mean), line+markers
      - W    : OPTRAM W at ALL satellite acquisition dates (across-well mean),
               line+markers — includes satellite dates with no WTD match
 
    Differs from:
      - aoi_mean (paired): both only at matched pairs
      - full:  full WTD line but W as points only
    Here each series is complete on its own dates, so you see the true temporal
    sampling of each measurement.
 
    paired   : DataFrame [well_id, date, <w_col>, WTD]. W is taken from ALL rows
               (regardless of WTD match); the WTD column here is ignored.
    wtd_full : the FULL WTD table [date, WTD, well_id] (all observations).
    connect_gaps : if False, break the W line across large date gaps (>60 d) so
               long cloudy stretches are not connected by a misleading straight line.
    """
    import numpy as np
    import matplotlib.dates as mdates
    import pandas as pd
    
    d = paired.copy()
    d["date"] = pd.to_datetime(d["date"])
    wf = wtd_full.copy()
    wf["date"] = pd.to_datetime(wf["date"])
 
    # W at ALL satellite dates (across-well mean), independent of WTD matching
    w_ser = (d.dropna(subset=[w_col]).groupby("date")[w_col].agg(w_agg)
             .reset_index().sort_values("date"))
    # WTD full (across-well mean per day)
    wtd_ser = wf.groupby("date")["WTD"].mean().reset_index().sort_values("date")
 
    fig, ax = plt.subplots(figsize=figsize, dpi=130)
 
    # optionally break the W line over long gaps (insert NaN so plot lifts the pen)
    wx, wy = w_ser["date"].values, w_ser[w_col].values
    if not connect_gaps and len(wx) > 1:
        gaps = np.diff(wx).astype("timedelta64[D]").astype(int) > gap_days
        insert_at = np.flatnonzero(gaps) + 1
        wx = np.insert(wx.astype("datetime64[ns]"), insert_at, np.datetime64("NaT"))
        wy = np.insert(wy, insert_at, np.nan)
 
    ax.plot(wx, wy, "o-", color=WET_COLOR, ms=w_ms, lw=1.2, alpha=w_alpha,
            label=w_label)
    ax.set_ylabel(w_label, color=WET_COLOR); ax.set_ylim(*w_ylim)
    ax.tick_params(axis="y", labelcolor=WET_COLOR)
 
    ax2 = ax.twinx()
    ax2.plot(wtd_ser["date"], wtd_ser["WTD"], "s-", color=DRY_COLOR, ms=2.5,
             lw=1.0, alpha=0.8, label=wtd_label)
    ax2.set_ylabel(wtd_label, color=DRY_COLOR)
    ax2.tick_params(axis="y", labelcolor=DRY_COLOR)
    if invert_wtd:
        ax2.invert_yaxis()
 
    ax.set_title(title or "OPTRAM W and WTD — independent time series")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if xlim is not None:
        ax.set_xlim(pd.Timestamp(xlim[0]), pd.Timestamp(xlim[1]))
    for lab in ax.get_xticklabels():
        lab.set_rotation(45); lab.set_ha("right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig