"""
readers/sentinel2.py — read Sentinel-2 bands from STAC-discovered scenes.
 
This is the discovery->reading handoff for path (a). A SceneRecord from
discovery.search_s2_l2a already carries exact /eodata band paths, so we skip
the old granule-globbing entirely and read the paths STAC handed us.
 
Reuses the same science-relevant logic as the original reader:
  - Baseline 04.00 DN offset (post 2022-01-25)
  - B11 (20m) resampled to the 10m grid (bilinear)
  - SCL (20m) resampled to 10m (nearest — categorical)
  - reflectance scaling, invalid -> NaN
 
Consumes discovery.SceneRecord.
 
Usage:
    from moorgruenfe.discovery import search_s2_l2a, has_bands
    from moorgruenfe.readers.sentinel2 import read_scene_bands, OPTRAM_BANDS
 
    scenes = search_s2_l2a(lon=12.7335, lat=52.6916,
                           start="2024-06-01", end="2024-08-31", max_cloud=10)
    usable = [s for s in scenes if has_bands(s, OPTRAM_BANDS)]
    data = read_scene_bands(usable[0], lat=52.6916, lon=12.7335, half_km=2.5)
"""
 
from __future__ import annotations
import os
import datetime as dt
 
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
 
from ..config import S3_ENDPOINT_EODATA, AWS_PROFILE_EODATA
 
 
def configure_gdal_eodata() -> None:
    """
    Configure the GDAL/rasterio environment to read EODATA over S3 (/vsis3).
    Call ONCE before reading any bands. Values come from config.py, so the
    endpoint is defined in exactly one place.
 
    Without this, GDAL has no S3 endpoint/profile and fails with
    'The AWS Access Key Id you provided does not exist in our records.'
    """
    endpoint = S3_ENDPOINT_EODATA.replace("https://", "").replace("http://", "")
    os.environ["AWS_S3_ENDPOINT"] = endpoint            # eodata.cloudferro.com
    os.environ["AWS_VIRTUAL_HOSTING"] = "FALSE"          # path-style for non-AWS S3
    os.environ["AWS_HTTPS"] = "YES"
    os.environ["AWS_PROFILE"] = AWS_PROFILE_EODATA       # "eodata"
 
# ---------------------------------------------------------------------------
# Constants (will move to config.py / readers.sentinel2 in the refactor)
# ---------------------------------------------------------------------------
BASELINE_0400_DATE = dt.date(2022, 1, 25)
S2_QUANT = 10000.0
 
# Bands OPTRAM needs. Declared here (reader/workflow side), NOT in discovery.
# B03 (Green) added for OmniCloudMask (needs Red/Green/NIR); OPTRAM math itself
# uses B04/B08/B11 only.
OPTRAM_BANDS = ["B04_10m", "B03_10m", "B02_10m", "B08_10m", "B11_20m", "B12_20m", "SCL_20m"]
 
# SCL classes to drop before analysis (clouds, shadow, water, snow, bad pixels)
SCL_MASK_OUT_DEFAULT = (0, 1, 3, 6, 8, 9, 10, 11)
SCL_CLASSES = {
    0: "no_data", 1: "saturated_defective", 2: "dark_area_pixels",
    3: "cloud_shadow", 4: "vegetation", 5: "not_vegetated", 6: "water",
    7: "unclassified", 8: "cloud_medium_prob", 9: "cloud_high_prob",
    10: "thin_cirrus", 11: "snow_ice",
}
 
 
def _has_dn_offset(scene) -> bool:
    return scene.date >= BASELINE_0400_DATE
 
 
def _read_window(path: str, lat: float, lon: float, half_km: float,
                 resample_factor: int = 1, resampling=Resampling.bilinear):
    """
    Read a square window around (lat,lon) from a single band file.
    resample_factor=2 upsamples a 20m band onto the 10m grid.
    Returns (array_float32, transform, crs, shape).
    """
    with rasterio.open(path) as src:
        half_m = half_km * 1000.0
        cx, cy = transform_bounds("EPSG:4326", src.crs, lon, lat, lon, lat)[:2]
        win = from_bounds(cx - half_m, cy - half_m, cx + half_m, cy + half_m,
                          src.transform)
        if resample_factor != 1:
            out_h = int(round(win.height * resample_factor))
            out_w = int(round(win.width * resample_factor))
            arr = src.read(1, window=win, out_shape=(out_h, out_w),
                           resampling=resampling)
            transform = src.window_transform(win)
            # transform scale must reflect the finer grid
            transform = transform * transform.scale(1 / resample_factor,
                                                    1 / resample_factor)
        else:
            arr = src.read(1, window=win)
            transform = src.window_transform(win)
        return arr, transform, src.crs, arr.shape
 
 
def read_scene_bands(scene, lat: float, lon: float, half_km: float = 2.5,
                     use_vsis3: bool = True, read_scl: bool = True,
                     read_green: bool = True, read_b12: bool = True) -> dict:
    """
    Read B04, B08, B11 (+SCL, +B03 Green) for a discovered scene, clipped to a
    window, using the /eodata band paths STAC already provided (no globbing).
 
    Returns dict with reflectance arrays (float32 0-1), optional 'SCL' (uint8),
    optional 'B03' (Green reflectance), and 'rgn_for_ocm' (a (3,H,W) offset-
    corrected DN stack of Red/Green/NIR for OmniCloudMask), plus
    'transform','crs','shape','scene'.
    """
    mode = "vsis3" if use_vsis3 else "mount"
 
    # --- 10m bands: B04, B08 (reference grid) ---
    red, transform, crs, shape = _read_window(
        scene.band("B04_10m", mode), lat, lon, half_km)
    nir, _, _, _ = _read_window(scene.band("B08_10m", mode), lat, lon, half_km)
 
    green = None
    if read_green:
        green, _, _, _ = _read_window(scene.band("B03_10m", mode), lat, lon, half_km)
 
    # Blue (B02, 10m) — needed for EVI. Read whenever green is read (same use-cases).
    blue = None
    if read_green:
        blue, _, _, _ = _read_window(scene.band("B02_10m", mode), lat, lon, half_km)
 
    # --- 20m band B11 -> 10m ---
    swir, _, _, _ = _read_window(
        scene.band("B11_20m", mode), lat, lon, half_km,
        resample_factor=2, resampling=Resampling.bilinear)
 
    # --- 20m band B12 (SWIR-2) -> 10m ---
    # B12 (~2190 nm) is additionally sensitive to organic matter/lignin/cellulose,
    # of interest over organic peat soils; read it like B11 for an OPTRAM SWIR
    # comparison. Optional (read_b12).
    swir2 = None
    if read_b12:
        swir2, _, _, _ = _read_window(
            scene.band("B12_20m", mode), lat, lon, half_km,
            resample_factor=2, resampling=Resampling.bilinear)
 
    red = red.astype("float32")
    nir = nir.astype("float32")
    swir = swir.astype("float32")
    if green is not None:
        green = green.astype("float32")
    if blue is not None:
        blue = blue.astype("float32")
    if swir2 is not None:
        swir2 = swir2.astype("float32")
 
    # align resampled B11 to reference shape if off by a pixel
    h, w = shape
    if swir.shape != shape:
        swir = swir[:h, :w]
    if swir2 is not None and swir2.shape != shape:
        swir2 = swir2[:h, :w]
 
    # DN -> reflectance with Baseline 04.00 offset
    offset = -1000.0 if _has_dn_offset(scene) else 0.0
 
    # Build the (3,H,W) Red/Green/NIR stack for OmniCloudMask from offset-
    # corrected DN (0-10000-ish). OCM handles the scaling internally.
    rgn = None
    if green is not None:
        r_dn = np.clip(red + offset, 0, None)
        g_dn = np.clip(green + offset, 0, None)
        n_dn = np.clip(nir + offset, 0, None)
        rgn = np.stack([r_dn, g_dn, n_dn], axis=0).astype("float32")
 
    for a in (red, nir, swir):
        a += offset
        a /= S2_QUANT
        a[a <= 0] = np.nan
    if green is not None:
        green += offset
        green /= S2_QUANT
        green[green <= 0] = np.nan
    if blue is not None:
        blue += offset
        blue /= S2_QUANT
        blue[blue <= 0] = np.nan
    if swir2 is not None:
        swir2 += offset
        swir2 /= S2_QUANT
        swir2[swir2 <= 0] = np.nan
 
    out = {"B04": red, "B08": nir, "B11": swir,
           "transform": transform, "crs": crs, "shape": shape, "scene": scene}
    if green is not None:
        out["B03"] = green
        out["rgn_for_ocm"] = rgn
    if blue is not None:
        out["B02"] = blue
    if swir2 is not None:
        out["B12"] = swir2
 
    # --- SCL 20m -> 10m nearest (categorical) ---
    if read_scl:
        scl, _, _, _ = _read_window(
            scene.band("SCL_20m", mode), lat, lon, half_km,
            resample_factor=2, resampling=Resampling.nearest)
        scl = scl.astype("uint8")
        if scl.shape != shape:
            scl = scl[:h, :w]
        out["SCL"] = scl
 
    return out
 
 
# --- SCL masking helpers (same semantics as before) ---
def scl_mask(scl: np.ndarray, mask_out=SCL_MASK_OUT_DEFAULT) -> np.ndarray:
    return ~np.isin(scl, np.asarray(mask_out, dtype=scl.dtype))
 
 
def apply_mask(arr: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = arr.astype("float32", copy=True)
    out[~keep] = np.nan
    return out
 
 
def scl_summary(scl: np.ndarray) -> dict:
    total = scl.size
    vals, counts = np.unique(scl, return_counts=True)
    return {SCL_CLASSES.get(int(v), f"class_{int(v)}"): round(100 * c / total, 1)
            for v, c in zip(vals, counts)}
 
 
# ---------------------------------------------------------------------------
# OmniCloudMask (deep-learning cloud + shadow detection)
# ---------------------------------------------------------------------------
# OCM class codes in the output mask:
OCM_CLASSES = {0: "clear", 1: "thick_cloud", 2: "thin_cloud", 3: "cloud_shadow"}
OCM_MASK_OUT_DEFAULT = (1, 2, 3)   # drop thick+thin cloud + shadow; keep 0=clear
 
 
def omnicloudmask_keep(rgn_stack: np.ndarray,
                       mask_out=OCM_MASK_OUT_DEFAULT) -> np.ndarray:
    """
    Run OmniCloudMask on a (3,H,W) Red/Green/NIR stack and return a boolean
    KEEP mask (True = clear land to keep).
 
    `rgn_stack` is the 'rgn_for_ocm' array from read_scene_bands (offset-corrected
    DN, Red/Green/NIR). OmniCloudMask downloads its model from HuggingFace on
    first use (set HF_HOME to a persistent path). CPU-capable.
 
    Drops OCM classes in `mask_out` (default: thick cloud, thin cloud, shadow).
    This catches thin cloud and haze that SCL often misses — the likely cause of
    contaminated low-NDVI pixels dragging the OPTRAM wet edge negative.
    """
    from omnicloudmask import predict_from_array
 
    # OCM expects (3,H,W) with Red, Green, NIR. Returns (1,H,W) class mask.
    pred = predict_from_array(rgn_stack)
    cls = np.asarray(pred).squeeze()  # -> (H,W)
    keep = ~np.isin(cls, np.asarray(mask_out))
    return keep
 
 
def ocm_summary(rgn_stack: np.ndarray) -> dict:
    """Percentage of pixels in each OmniCloudMask class — scene-quality readout."""
    from omnicloudmask import predict_from_array
    cls = np.asarray(predict_from_array(rgn_stack)).squeeze()
    total = cls.size
    vals, counts = np.unique(cls, return_counts=True)
    return {OCM_CLASSES.get(int(v), f"class_{int(v)}"): round(100 * c / total, 1)
            for v, c in zip(vals, counts)}