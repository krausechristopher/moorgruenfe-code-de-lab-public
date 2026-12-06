"""
derive.py — turn cached RawScenes into per-config NDVI/STR arrays (the knobs).
 
POST-REFACTOR HOME: workflows/optram/derive.py (knows about VIs, masks, filters —
OPTRAM-workflow concerns; distinct from the GENERIC scene_cache.py which does not).
 
Given a cached RawScene (raw bands + SCL + OCM mask), `derive` applies the chosen
downstream knobs — vegetation index, cloud-mask strategy, optional SCL-vegetation
prefilter — and returns a SceneArrays (VI + STR, masked). The comparison sweep
calls this many times over the SAME cached scenes with different knobs, so nothing
is re-read.
"""
 
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
 
from ..indices import compute_vi, str_index
 
# SCL classes (Sentinel-2 L2A)
SCL_MASK_OUT_DEFAULT = (0, 1, 3, 6, 8, 9, 10, 11)   # clouds/shadow/water/snow/bad
SCL_VEG_CLASSES = (4, 5)                             # vegetation, not-vegetated(bare)
 
 
@dataclass
class SceneArrays:
    date: object
    cloud: float
    vi: np.ndarray
    strv: np.ndarray
    transform: object
    crs: object
    shape: tuple
    keep_frac: float = 1.0
 
 
def _mask_keep(raw, mask: str) -> np.ndarray:
    """Boolean keep-mask from a RawScene per strategy: scl / ocm / both."""
    scl_keep = ~np.isin(raw.scl, np.asarray(SCL_MASK_OUT_DEFAULT, dtype=raw.scl.dtype))
    if mask == "scl":
        return scl_keep
    if mask == "ocm":
        if raw.ocm_keep is None:
            raise ValueError("OCM mask not cached for this scene.")
        return raw.ocm_keep
    if mask == "both":
        if raw.ocm_keep is None:
            raise ValueError("OCM mask not cached for this scene.")
        return scl_keep & raw.ocm_keep
    raise ValueError(f"unknown mask '{mask}' (use scl/ocm/both)")
 
 
def _veg_filter(raw) -> np.ndarray:
    """Boolean mask: True where SCL is a vegetation/bare class (4,5)."""
    return np.isin(raw.scl, np.asarray(SCL_VEG_CLASSES, dtype=raw.scl.dtype))
 
 
def derive(raw, vi: str = "ndvi", mask: str = "scl",
           veg_only: bool = False, swir_band: str = "B11") -> SceneArrays:
    """
    Compute VI + STR for a cached RawScene under the chosen knobs.
 
    vi        : "ndvi" | "savi" | "evi" | "kndvi"   (VI x-axis)
    mask      : "scl" | "ocm" | "both"              (cloud masking)
    veg_only  : optional SCL vegetation/bare prefilter.
    swir_band : "B11" (SWIR-1, default) or "B12" (SWIR-2) for the STR proxy.
                B12 is additionally organic-matter sensitive — a comparison
                variant for organic peat soils.
    """
    keep = _mask_keep(raw, mask)
    if veg_only:
        keep = keep & _veg_filter(raw)
 
    vi_arr = compute_vi(vi, raw.bands).astype("float32")
    if swir_band not in raw.bands:
        raise ValueError(f"SWIR band '{swir_band}' not in cached scene "
                         f"(have {list(raw.bands)}); re-gather with it included.")
    swir = raw.bands[swir_band].astype("float32")
    st = str_index(swir)
 
    vi_arr = np.where(keep, vi_arr, np.nan)
    st = np.where(keep, st, np.nan)
 
    return SceneArrays(date=raw.date, cloud=raw.cloud, vi=vi_arr, strv=st,
                       transform=raw.transform, crs=raw.crs, shape=raw.shape,
                       keep_frac=float(np.mean(keep)))
 
 
def derive_all(raws, vi="ndvi", mask="scl", veg_only=False, swir_band="B11") -> list[SceneArrays]:
    """Derive SceneArrays for a list of cached RawScenes under one config."""
    out = []
    for r in raws:
        try:
            out.append(derive(r, vi=vi, mask=mask, veg_only=veg_only, swir_band=swir_band))
        except Exception as e:
            print(f"  derive skip {r.date}: {e}")
    return out
 
 
# ---------------------------------------------------------------------------
# density-colored feature-space scatter (rOPTRAM-style)
# ---------------------------------------------------------------------------
def plot_feature_space(scenes, edges=None, ax=None, bins=200,
                       vi_name="VI", title=None, max_points=None):
    """
    Density-colored VI-STR scatter (2D histogram / hexbin) with optional edge
    overlay. Density coloring shows WHERE the pixel mass is — so sparse outliers
    (e.g. the open-water blob) are visually distinct from the dense core that the
    edges should track.
    """
    import matplotlib.pyplot as plt
    from .. trapezoid import evaluate_edge  # local import to avoid cycle at import
 
    vi = np.concatenate([s.vi.ravel() for s in scenes])
    st = np.concatenate([s.strv.ravel() for s in scenes])
    m = np.isfinite(vi) & np.isfinite(st)
    vi, st = vi[m], st[m]
 
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
 
    hb = ax.hexbin(vi, st, gridsize=bins, mincnt=1, bins="log", cmap="viridis")
    plt.colorbar(hb, ax=ax, label="log10(pixel count)")
 
    if edges is not None:
        xs = np.linspace(0, 0.9, 100)
        ax.plot(xs, evaluate_edge(edges.dry, edges.kind, xs), "r-", lw=2, label="dry")
        ax.plot(xs, evaluate_edge(edges.wet, edges.kind, xs), "w-", lw=2, label="wet")
        ax.legend()
 
    ax.set_xlabel(vi_name); ax.set_ylabel("STR")
    if title:
        ax.set_title(title)
    ax.set_ylim(0, np.nanpercentile(st, 99))
    return ax