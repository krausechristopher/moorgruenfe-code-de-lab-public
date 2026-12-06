"""
indices.py — vegetation indices for the OPTRAM x-axis, plus STR.
 
OPTRAM plots a vegetation index (VI) against SWIR Transformed Reflectance (STR).
The classic VI is NDVI, but NDVI SATURATES over dense vegetation — a real problem
for dense fen grassland, where the VI range compresses and the trapezoid is hard
to define. SAVI, EVI, and kNDVI each mitigate saturation differently, so we make
the VI a swappable choice and compare them.
 
All VIs take reflectance arrays (0-1, NaN for invalid) and return an array in
roughly [-1, 1] (kNDVI in [0,1]). Band inputs:
  NDVI  : Red (B04), NIR (B08)
  SAVI  : Red, NIR                 (+ soil factor L)
  EVI   : Red, NIR, Blue (B02)
  kNDVI : Red, NIR                 (kernel NDVI; strong anti-saturation)
"""
 
from __future__ import annotations
import numpy as np
 
 
def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index. Saturates at high biomass."""
    return (nir - red) / (nir + red)
 
 
def savi(red: np.ndarray, nir: np.ndarray, L: float = 0.5) -> np.ndarray:
    """
    Soil-Adjusted Vegetation Index (Huete 1988). L is the soil-brightness factor
    (0.5 is the common default; L=0 reduces to NDVI, L=1 for very low cover).
    Reduces soil-background influence and mild saturation vs NDVI.
    """
    return (1.0 + L) * (nir - red) / (nir + red + L)
 
 
def evi(red: np.ndarray, nir: np.ndarray, blue: np.ndarray,
        G: float = 2.5, C1: float = 6.0, C2: float = 7.5,
        L: float = 1.0, clip: bool = True) -> np.ndarray:
    """
    Enhanced Vegetation Index (Huete et al. 2002). Uses Blue to correct aerosols,
    less prone to saturation over dense canopies than NDVI. Needs B02 (Blue).
 
    EVI is unstable where the denominator (NIR + C1*Red - C2*Blue + L) approaches
    zero — typically over water/bright non-vegetated surfaces — producing
    non-physical spikes. We NaN-out a near-zero denominator and (by default) clip
    the result to the physical [-1, 1] range.
    """
    denom = nir + C1 * red - C2 * blue + L
    with np.errstate(invalid="ignore", divide="ignore"):
        out = G * (nir - red) / denom
    # denominator near zero -> non-physical, mark invalid
    out = np.where(np.abs(denom) < 1e-6, np.nan, out)
    if clip:
        out = np.where(np.isfinite(out), np.clip(out, -1.0, 1.0), out)
    return out
 
 
def kndvi(red: np.ndarray, nir: np.ndarray, sigma: str | float = "auto") -> np.ndarray:
    """
    Kernel NDVI (Camps-Valls et al. 2021): kNDVI = tanh( (NDVI)^2 / (2 sigma^2) )
    ... in the common simplified form with sigma = 0.5*(NIR+Red) it reduces to
        kNDVI = tanh(NDVI^2)
    which is the widely used, parameter-free version. Strongest anti-saturation
    of the four — good for dense vegetation like fen grassland.
 
    sigma="auto" uses the parameter-free tanh(NDVI^2). A float sigma uses the
    general kernel form with a fixed length-scale.
    """
    nd = (nir - red) / (nir + red)
    if sigma == "auto":
        return np.tanh(nd * nd)
    s = float(sigma)
    return np.tanh((nd * nd) / (2.0 * s * s))
 
 
def str_index(swir: np.ndarray) -> np.ndarray:
    """SWIR Transformed Reflectance (Sadeghi et al. 2017): STR = (1-SWIR)^2/(2 SWIR)."""
    return (1.0 - swir) ** 2 / (2.0 * swir)
 
 
# registry so workflows/comparison can select a VI by name
VI_FUNCS = {
    "ndvi": lambda b: ndvi(b["B04"], b["B08"]),
    "savi": lambda b: savi(b["B04"], b["B08"]),
    "evi":  lambda b: evi(b["B04"], b["B08"], b["B02"]),
    "kndvi": lambda b: kndvi(b["B04"], b["B08"]),
}
# which bands each VI needs (for cache/read completeness checks)
VI_BANDS = {
    "ndvi": ["B04", "B08"],
    "savi": ["B04", "B08"],
    "evi":  ["B04", "B08", "B02"],
    "kndvi": ["B04", "B08"],
}
 
 
def compute_vi(name: str, bands: dict) -> np.ndarray:
    """Compute a VI by name from a dict of reflectance arrays (keys like 'B04')."""
    if name not in VI_FUNCS:
        raise ValueError(f"unknown VI '{name}'; options: {list(VI_FUNCS)}")
    missing = [b for b in VI_BANDS[name] if b not in bands]
    if missing:
        raise ValueError(f"VI '{name}' needs bands {missing} not present.")
    return VI_FUNCS[name](bands)