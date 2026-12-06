"""
scene_viz.py — visualize what the sensor captured: RGB + individual bands.
 
POST-REFACTOR HOME: workflows/scene_viz.py (or core/viz.py — source-agnostic).
 
Plots cached RawScenes so you can SEE the study area: a true-color RGB, individual
band reflectances, and the derived VI. Works on a single scene OR a temporal
COMPOSITE (mean / median) over the whole study period — a cloud-reduced mosaic
that shows the "typical" surface.
 
Uses the cached raw bands (B02/B03/B04/B08/B11), so it costs nothing beyond a
cache read.
"""
 
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
 
 
def _stretch(band, lo_pct=2, hi_pct=98):
    """Percentile contrast stretch to [0,1] for display."""
    b = band.astype("float32")
    finite = np.isfinite(b)
    if not finite.any():
        return np.zeros_like(b)
    lo, hi = np.nanpercentile(b[finite], [lo_pct, hi_pct])
    if hi <= lo:
        return np.clip(b, 0, 1)
    return np.clip((b - lo) / (hi - lo), 0, 1)
 
 
def _composite(raws, band_key, how="median", mask_attr=None):
    """
    Temporal composite of one band across scenes.
    how : "median" (robust, cloud-reducing) | "mean".
    mask_attr : if "scl"/"ocm", NaN-out masked pixels before compositing so the
                composite reflects clear observations only.
    """
    stack = []
    for r in raws:
        b = r.bands[band_key].astype("float32").copy()
        if mask_attr == "ocm" and r.ocm_keep is not None:
            b = np.where(r.ocm_keep, b, np.nan)
        elif mask_attr == "scl" and r.scl is not None:
            from .derive import SCL_MASK_OUT_DEFAULT
            keep = ~np.isin(r.scl, np.asarray(SCL_MASK_OUT_DEFAULT, dtype=r.scl.dtype))
            b = np.where(keep, b, np.nan)
        stack.append(b)
    arr = np.stack(stack, axis=0)
    all_nan = np.all(~np.isfinite(arr), axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            comp = (np.nanmedian(arr, axis=0) if how == "median"
                    else np.nanmean(arr, axis=0))
    comp[all_nan] = np.nan   # explicitly NaN where every scene was NaN (no warning)
    return comp
 
 
def rgb(raws, how="median", mask=None, ax=None, title=None,
        lo_pct=2, hi_pct=98):
    """
    True-color RGB (R=B04, G=B03, B=B02). Single scene if len(raws)==1, else a
    temporal composite. `how` = median (default, cloud-reducing) or mean.
    """
    r = _composite(raws, "B04", how, mask)
    g = _composite(raws, "B03", how, mask)
    b = _composite(raws, "B02", how, mask)
    rgb_img = np.dstack([_stretch(r, lo_pct, hi_pct),
                         _stretch(g, lo_pct, hi_pct),
                         _stretch(b, lo_pct, hi_pct)])
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), dpi=130)
    ax.imshow(rgb_img)
    ax.set_title(title or f"True-color RGB ({how} of {len(raws)} scenes)"
                 + (f", mask={mask}" if mask else ""))
    ax.axis("off")
    return ax
 
 
def false_color(raws, how="median", mask=None, ax=None, title=None):
    """False-color infrared (R=B08 NIR, G=B04 Red, B=B03 Green) — vegetation red."""
    nir = _composite(raws, "B08", how, mask)
    red = _composite(raws, "B04", how, mask)
    grn = _composite(raws, "B03", how, mask)
    img = np.dstack([_stretch(nir), _stretch(red), _stretch(grn)])
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), dpi=130)
    ax.imshow(img)
    ax.set_title(title or f"False-color IR ({how})")
    ax.axis("off")
    return ax
 
 
def band_panels(raws, how="median", mask=None, bands=("B02", "B03", "B04", "B08", "B11"),
                cmap="gray", figsize=None):
    """Grid of individual band reflectances (composite or single scene)."""
    n = len(bands)
    figsize = figsize or (3.5 * n, 3.6)
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=130, squeeze=False)
    names = {"B02": "Blue", "B03": "Green", "B04": "Red",
             "B08": "NIR", "B11": "SWIR"}
    for ax, bk in zip(axes[0], bands):
        comp = _composite(raws, bk, how, mask)
        im = ax.imshow(_stretch(comp), cmap=cmap)
        ax.set_title(f"{bk} ({names.get(bk, '')})", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Band reflectances ({how} of {len(raws)} scenes)"
                 + (f", mask={mask}" if mask else ""), fontsize=12, y=1.02)
    fig.tight_layout()
    return fig
 
 
def vi_map(raws, vi="ndvi", how="median", mask="scl", ax=None, title=None,
           cmap="YlGn", vmin=-0.2, vmax=0.9, aoi=None, work_crs="EPSG:25833"):
    """Map of a vegetation index (composite), using the same masking as OPTRAM.
    Colourblind-safe sequential colormap; optional AOI overlay + georeferenced axes."""
    from .derive import derive_all
    scenes = derive_all(raws, vi=vi, mask=mask, veg_only=False)
    stack = np.stack([s.vi for s in scenes], axis=0)
    all_nan = np.all(~np.isfinite(stack), axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        comp = (np.nanmedian(stack, axis=0) if how == "median"
                else np.nanmean(stack, axis=0))
    comp[all_nan] = np.nan
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 7), dpi=130)
    t = raws[0].transform; H, W = raws[0].shape
    ext = (t.c, t.c + t.a * W, t.f + t.e * H, t.f)
    im = ax.imshow(comp, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, origin="upper")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=vi.upper())
    if aoi is not None:
        a = aoi.to_crs(work_crs) if hasattr(aoi, "to_crs") else aoi
        a.boundary.plot(ax=ax, color="#D98A29", lw=2.0, zorder=5)
    ax.set_title(title or f"{vi.upper()} ({how}, Maske={mask})")
    ax.set_xlabel("Ostwert [m]"); ax.set_ylabel("Nordwert [m]")
    ax.ticklabel_format(style="plain")
    return ax
 
 
def overview(raws, vi="ndvi", how="median", mask="scl", figsize=(16, 5)):
    """One-row overview: RGB | false-color | VI map — the study area at a glance."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=130)
    rgb(raws, how=how, mask=mask, ax=axes[0])
    false_color(raws, how=how, mask=mask, ax=axes[1])
    vi_map(raws, vi=vi, how=how, mask=mask, ax=axes[2])
    fig.tight_layout()
    return fig
 
 
def str_map(raws, how="median", mask="scl", ax=None, title=None,
            cmap="cividis", vmin=None, vmax=None, aoi=None, work_crs="EPSG:25833"):
    """
    Spatial map of SWIR-Transformed Reflectance (STR) — the OPTRAM y-axis.
    STR = (1-SWIR)^2 / (2 SWIR), composited over the scenes.
    """
    from ..indices import str_index
    from ..workflows.derive import _mask_keep
    stack = []
    for r in raws:
        keep = _mask_keep(r, mask)
        s = str_index(r.bands["B11"].astype("float32"))
        stack.append(np.where(keep, s, np.nan))
    arr = np.stack(stack, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = np.nanmedian(arr, 0) if how == "median" else np.nanmean(arr, 0)
    if vmax is None:
        vmax = float(np.nanpercentile(comp, 98))
    if vmin is None:
        vmin = float(np.nanpercentile(comp, 2))
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 7), dpi=130)
    t = raws[0].transform; H, W = raws[0].shape
    ext = (t.c, t.c + t.a * W, t.f + t.e * H, t.f)
    im = ax.imshow(comp, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, origin="upper")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="STR")
    if aoi is not None:
        a = aoi.to_crs(work_crs) if hasattr(aoi, "to_crs") else aoi
        a.boundary.plot(ax=ax, color="#B5E24F", lw=2.0, zorder=5)
    ax.set_title(title or f"STR ({how}, Maske={mask})")
    ax.set_xlabel("Ostwert [m]"); ax.set_ylabel("Nordwert [m]")
    ax.ticklabel_format(style="plain")
    return ax
 
 
def w_map(raws, edges, ax=None, title=None, mask="scl", vi="ndvi",
          cmap="YlGnBu", aoi=None, work_crs="EPSG:25833", how="median"):
    """
    Spatial map of OPTRAM relative soil moisture W, using FITTED edges (pass an
    OptramEdges — e.g. from a master-table row via edges_from_row). W is computed
    per pixel per scene and composited. Best used on a SINGLE date (pass one-scene
    raws) or a short wet/dry composite, not the full multi-year period.
    """
    from ..workflows.derive import derive
    from ..trapezoid import optram_w
    stack = []
    for r in raws:
        sa = derive(r, vi=vi, mask=mask)
        W = optram_w(sa.vi, sa.strv, edges)
        stack.append(W)
    arr = np.stack(stack, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = np.nanmedian(arr, 0) if how == "median" else np.nanmean(arr, 0)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 7), dpi=130)
    t = raws[0].transform; H, W_ = raws[0].shape
    ext = (t.c, t.c + t.a * W_, t.f + t.e * H, t.f)
    im = ax.imshow(comp, cmap=cmap, vmin=0, vmax=1, extent=ext, origin="upper")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OPTRAM W (0 = trocken, 1 = nass)")
    if aoi is not None:
        a = aoi.to_crs(work_crs) if hasattr(aoi, "to_crs") else aoi
        a.boundary.plot(ax=ax, color="#D98A29", lw=2.0, zorder=5)
    ax.set_title(title or "OPTRAM W")
    ax.set_xlabel("Ostwert [m]"); ax.set_ylabel("Nordwert [m]")
    ax.ticklabel_format(style="plain")
    return ax
 
 
def w_map_wet_dry(raws_wet, raws_dry, edges, aoi=None, mask="scl", vi="ndvi",
                  work_crs="EPSG:25833", figsize=(14, 6.5),
                  title_wet="Nasser Zustand", title_dry="Trockener Zustand"):
    """
    Two-panel W map contrasting a WET date/period and a DRY one — the spatial
    complement to the W time series. Pass the RawScene lists for each.
    """
    fig, (axw, axd) = plt.subplots(1, 2, figsize=figsize, dpi=130)
    w_map(raws_wet, edges, ax=axw, mask=mask, vi=vi, aoi=aoi, work_crs=work_crs,
          title=title_wet)
    w_map(raws_dry, edges, ax=axd, mask=mask, vi=vi, aoi=aoi, work_crs=work_crs,
          title=title_dry)
    fig.tight_layout()
    return fig, (axw, axd)