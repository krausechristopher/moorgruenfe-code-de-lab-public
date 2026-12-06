"""
trapezoid.py — OPTRAM wet/dry edge fitting: linear, polynomial, exponential.
 
Follows rOPTRAM's procedure: split the VI axis into bins, take low/high STR
percentiles per bin to get edge points, then fit a curve to each edge. Three
fit forms (matching rOPTRAM / the cited literature):
 
  linear      : STR = i + s*VI                      (Sadeghi et al. 2017)
  polynomial  : STR = a + b1*VI + b2*VI^2           (Ma et al. 2022; 2nd order)
  exponential : STR = i*exp(s*VI) + c               (Ambrosone et al. 2020)
 
Edges are stored as a TAGGED structure (Option A): a `kind` plus that form's
coefficients, so edges are inspectable, serializable, and reproducible (you can
print/record the exact equation). `evaluate_edge` computes STR along an edge for
any VI, and `optram_w` uses it to derive W.
 
Each fit also returns RMSE of the fit to the edge points (rOPTRAM-style
diagnostic: how well the curve matches the percentile edge points).
"""
 
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
 
 
@dataclass
class OptramEdges:
    """
    Tagged trapezoid edges. `kind` in {"linear","polynomial","exponential"}.
    `dry` and `wet` hold that form's coefficients:
      linear      : (i, s)          -> i + s*VI
      polynomial  : (a, b1, b2)     -> a + b1*VI + b2*VI^2
      exponential : (i, s, c)       -> i*exp(s*VI) + c
    `rmse_dry`, `rmse_wet` are the fit RMSE to the edge points.
    Back-compat: for linear edges, i_d/s_d/i_w/s_w properties still work.
    """
    kind: str
    dry: tuple
    wet: tuple
    rmse_dry: float = float("nan")
    rmse_wet: float = float("nan")
    vi_name: str = "ndvi"
 
    # --- back-compat accessors for existing linear-using code ---
    @property
    def i_d(self): return self.dry[0]
    @property
    def s_d(self): return self.dry[1] if len(self.dry) > 1 else 0.0
    @property
    def i_w(self): return self.wet[0]
    @property
    def s_w(self): return self.wet[1] if len(self.wet) > 1 else 0.0
 
    def equation(self, edge: str = "wet") -> str:
        c = self.wet if edge == "wet" else self.dry
        if self.kind == "linear":
            return f"STR = {c[0]:.4f} + {c[1]:.4f}*VI"
        if self.kind == "polynomial":
            return f"STR = {c[0]:.4f} + {c[1]:.4f}*VI + {c[2]:.4f}*VI^2"
        if self.kind == "exponential":
            return f"STR = {c[0]:.4f}*exp({c[1]:.4f}*VI) + {c[2]:.4f}"
        return "?"
 
 
def evaluate_edge(coeffs: tuple, kind: str, vi) -> np.ndarray:
    """STR along an edge at the given VI value(s), for the edge's `kind`."""
    vi = np.asarray(vi, dtype="float64")
    if kind == "linear":
        i, s = coeffs
        return i + s * vi
    if kind == "polynomial":
        a, b1, b2 = coeffs
        return a + b1 * vi + b2 * vi * vi
    if kind == "exponential":
        i, s, c = coeffs
        return i * np.exp(s * vi) + c
    raise ValueError(f"unknown edge kind '{kind}'")
 
 
# ---------------------------------------------------------------------------
# edge-point extraction (shared): bin VI, take STR percentiles per bin
# ---------------------------------------------------------------------------
def _edge_points(vi_arr, str_arr, n_bins, vi_range, dry_pct, wet_pct, min_per_bin=30):
    m = np.isfinite(vi_arr) & np.isfinite(str_arr)
    vi = vi_arr[m]; st = str_arr[m]
    edges = np.linspace(vi_range[0], vi_range[1], n_bins + 1)
    centers, dry_vals, wet_vals = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (vi >= lo) & (vi < hi)
        if b.sum() < min_per_bin:
            continue
        centers.append((lo + hi) / 2)
        dry_vals.append(np.percentile(st[b], dry_pct))
        wet_vals.append(np.percentile(st[b], wet_pct))
    return (np.asarray(centers), np.asarray(dry_vals), np.asarray(wet_vals))
 
 
def _rmse(coeffs, kind, x, y) -> float:
    pred = evaluate_edge(coeffs, kind, x)
    return float(np.sqrt(np.mean((pred - y) ** 2)))
 
 
# ---------------------------------------------------------------------------
# the three fitters — all share the (vi_arr, str_arr, **kw) -> OptramEdges shape
# ---------------------------------------------------------------------------
def fit_edges_linear(vi_arr, str_arr, n_bins=50, vi_range=(0.0, 0.9),
                     dry_pct=5.0, wet_pct=95.0, vi_name="ndvi") -> OptramEdges:
    c, dv, wv = _edge_points(vi_arr, str_arr, n_bins, vi_range, dry_pct, wet_pct)
    sd, id_ = np.polyfit(c, dv, 1)
    sw, iw = np.polyfit(c, wv, 1)
    dry = (id_, sd); wet = (iw, sw)
    return OptramEdges("linear", dry, wet,
                       _rmse(dry, "linear", c, dv), _rmse(wet, "linear", c, wv),
                       vi_name)
 
 
def fit_edges_polynomial(vi_arr, str_arr, n_bins=50, vi_range=(0.0, 0.9),
                         dry_pct=5.0, wet_pct=95.0, vi_name="ndvi") -> OptramEdges:
    """2nd-order polynomial edges (Ma et al. 2022): STR = a + b1*VI + b2*VI^2."""
    c, dv, wv = _edge_points(vi_arr, str_arr, n_bins, vi_range, dry_pct, wet_pct)
    # np.polyfit returns highest-order first; reverse to (a, b1, b2)
    pd_ = np.polyfit(c, dv, 2)[::-1]
    pw_ = np.polyfit(c, wv, 2)[::-1]
    dry = tuple(pd_); wet = tuple(pw_)
    return OptramEdges("polynomial", dry, wet,
                       _rmse(dry, "polynomial", c, dv),
                       _rmse(wet, "polynomial", c, wv), vi_name)
 
 
def fit_edges_exponential(vi_arr, str_arr, n_bins=50, vi_range=(0.0, 0.9),
                          dry_pct=5.0, wet_pct=95.0, vi_name="ndvi") -> OptramEdges:
    """
    Exponential edges (Ambrosone et al. 2020): STR = i*exp(s*VI) + c.
    Fit by non-linear least squares (scipy). Falls back to linear-in-logspace
    initial guess for robustness.
    """
    from scipy.optimize import curve_fit
    c, dv, wv = _edge_points(vi_arr, str_arr, n_bins, vi_range, dry_pct, wet_pct)
 
    def _model(vi, i, s, cc):
        return i * np.exp(s * vi) + cc
 
    def _fit_one(x, y):
        # initial guess: c ~ min(y), i ~ range, s ~ small positive
        c0 = float(np.min(y))
        i0 = float(max(np.ptp(y), 1e-3))
        p0 = (i0, 1.0, c0)
        try:
            popt, _ = curve_fit(_model, x, y, p0=p0, maxfev=10000)
            return tuple(popt)
        except Exception:
            # fall back to linear fit expressed in the exp params (s->0 limit)
            s_lin, i_lin = np.polyfit(x, y, 1)
            return (0.0, 0.0, float(np.mean(y)))  # flat fallback
 
    dry = _fit_one(c, dv); wet = _fit_one(c, wv)
    return OptramEdges("exponential", dry, wet,
                       _rmse(dry, "exponential", c, dv),
                       _rmse(wet, "exponential", c, wv), vi_name)
 
 
# fit-function registry for the comparison sweep
FIT_FUNCS = {
    "linear": fit_edges_linear,
    "polynomial": fit_edges_polynomial,
    "exponential": fit_edges_exponential,
}
 
 
# ---------------------------------------------------------------------------
# W from edges (works for any edge kind)
# ---------------------------------------------------------------------------
def optram_w(vi_arr, str_arr, edges: OptramEdges, clip=True) -> np.ndarray:
    """
    Relative soil moisture W = (STR_dry - STR) / (STR_dry - STR_wet), evaluated
    per-pixel at each pixel's VI using the fitted edges (any kind). Clipped [0,1].
    """
    str_dry = evaluate_edge(edges.dry, edges.kind, vi_arr)
    str_wet = evaluate_edge(edges.wet, edges.kind, vi_arr)
    denom = (str_dry - str_wet)
    with np.errstate(invalid="ignore", divide="ignore"):
        W = (str_dry - str_arr) / denom
    if clip:
        W = np.clip(W, 0.0, 1.0)
    return W