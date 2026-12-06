"""
scene_cache.py — cache raw satellite scene reads to disk, derive indices on demand.
 
POST-REFACTOR HOME: core/scene_cache.py  (generic, sensor/workflow-agnostic).
This module deliberately knows NOTHING about OPTRAM, VIs, or edges. It caches the
EXPENSIVE part (band reads over /vsis3 + OCM inference) as RawScene objects, keyed
by (center, size, timeframe, tile, mask-inputs). Downstream code derives whatever
it needs (any VI, any mask choice, any filter) from the cached raw arrays — so a
single cache serves the whole comparison sweep without re-reading anything.
 
Design:
  RawScene   : per-scene cached payload — reflectance bands + SCL + OCM keep-mask
               + geo metadata (transform/crs/shape/date/cloud). NO derived indices.
  cache key  : encodes center, half_km, start, end, tile — NOT the VI/mask/filter
               knobs (those are applied downstream), so one cache = many configs.
  gather_and_cache(extent, ...) -> list[RawScene]   (reads+caches on miss, loads on hit)
 
Storage: compressed .npz per scene under a keyed directory. Disposable — delete to
reclaim space; the authoritative data is /eodata + S3.
"""
 
from __future__ import annotations
import os
import hashlib
from dataclasses import dataclass
from typing import Optional, Callable
 
import numpy as np
 
CACHE_ROOT_DEFAULT = "/data/scratch/scene_cache"
 
# bands cached so any VI (incl. EVI's Blue) can be derived downstream
CACHE_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
 
 
@dataclass
class RawScene:
    """One cached scene: raw reflectance + masks + geo. No derived indices."""
    date: object                 # datetime.date
    tile: str
    cloud: float
    bands: dict                  # {"B02":arr, "B03":arr, "B04":arr, "B08":arr, "B11":arr}
    scl: np.ndarray              # uint8 SCL classes
    ocm_keep: Optional[np.ndarray]  # bool OCM keep-mask (or None if not computed)
    transform: object
    crs: object
    shape: tuple
 
 
def _key(center_lon, center_lat, half_km, start, end, tile) -> str:
    """Readable + unique cache subdir name for a (window, timeframe) combination."""
    base = (f"c{center_lon:.4f}_{center_lat:.4f}_r{half_km:g}km_"
            f"{start}_{end}_{tile or 'anytile'}")
    # short hash guards against float/format edge cases while keeping name readable
    h = hashlib.md5(base.encode()).hexdigest()[:8]
    return f"{base}__{h}"
 
 
def _scene_path(cache_dir: str, rs_date, tile) -> str:
    return os.path.join(cache_dir, f"{rs_date}_{tile}.npz")
 
 
def _save_scene(path: str, rs: RawScene) -> None:
    np.savez_compressed(
        path,
        date=str(rs.date), tile=rs.tile, cloud=rs.cloud,
        **{f"band_{k}": v for k, v in rs.bands.items()},
        scl=rs.scl,
        ocm_keep=(rs.ocm_keep if rs.ocm_keep is not None
                  else np.zeros((0, 0), dtype=bool)),
        has_ocm=(rs.ocm_keep is not None),
        transform=np.asarray(rs.transform, dtype="float64"),
        crs=str(rs.crs), shape=np.asarray(rs.shape),
    )
 
 
def _load_scene(path: str) -> RawScene:
    import datetime as dt
    from affine import Affine
    z = np.load(path, allow_pickle=False)
    bands = {k[5:]: z[k] for k in z.files if k.startswith("band_")}
    has_ocm = bool(z["has_ocm"])
    ocm = z["ocm_keep"] if has_ocm else None
    t = z["transform"]
    transform = Affine(*t[:6]) if t.size >= 6 else None
    d = str(z["date"])
    date = dt.date.fromisoformat(d) if "-" in d else d
    return RawScene(
        date=date, tile=str(z["tile"]), cloud=float(z["cloud"]),
        bands=bands, scl=z["scl"], ocm_keep=ocm,
        transform=transform, crs=str(z["crs"]), shape=tuple(z["shape"]),
    )
 
 
def cache_dir_for(extent, start, end, tile, cache_root=CACHE_ROOT_DEFAULT) -> str:
    """Return (and create) the cache directory for a window+timeframe."""
    minx, miny, maxx, maxy = extent.bbox_4326
    clon, clat = (minx + maxx) / 2, (miny + maxy) / 2
    half_km = _extent_half_km(extent)
    d = os.path.join(cache_root, _key(clon, clat, half_km, start, end, tile))
    os.makedirs(d, exist_ok=True)
    return d
 
 
def _extent_half_km(extent) -> float:
    """Half the larger side of the extent bbox, in km (native CRS aware)."""
    import math
    minx, miny, maxx, maxy = extent.geometry.bounds
    crs = str(extent.crs).upper()
    if crs in ("EPSG:4326", "WGS84"):
        latc = (miny + maxy) / 2
        mx = (maxx - minx) * 111000 * math.cos(math.radians(latc))
        my = (maxy - miny) * 111000
        side = max(mx, my)
    else:
        side = max(maxx - minx, maxy - miny)
    return (side / 2.0) / 1000.0
 
 
def gather_and_cache(extent, start: str, end: str,
                     read_scene_fn: Callable, discover_fn: Callable,
                     ocm_fn: Optional[Callable] = None,
                     tile: Optional[str] = None,
                     max_cloud: float = 10.0,
                     compute_ocm: bool = True,
                     cache_root: str = CACHE_ROOT_DEFAULT,
                     n_workers: int = 1,
                     verbose: bool = True) -> list[RawScene]:
    """
    Return RawScenes for the window+timeframe, reading+caching on miss, loading
    on hit. Generic: caller injects the discovery, reading, and (optional) OCM
    functions so this module stays sensor-agnostic.
 
    n_workers : bounded thread pool for the BAND READS only (I/O-bound over
        /vsis3). Default 1 (serial, safest). Use 4-6 for the big 8-year gather to
        cut I/O wait; higher risks STAC/S3 rate-limiting (the endpoint throttles).
        OCM inference and disk writes stay serial (CPU/memory-bound; parallelizing
        them would thrash and gains little). Reads are threaded because GDAL/vsis3
        releases the GIL during I/O.
 
    read_scene_fn(record, lat, lon, half_km) -> dict with band arrays + 'SCL' +
        'rgn_for_ocm' + transform/crs/shape   (i.e. readers.read_scene_bands)
    discover_fn(geometry, start, end, max_cloud) -> list of scene records
    ocm_fn(rgn_stack) -> bool keep-mask       (i.e. readers.omnicloudmask_keep)
    """
    cache_dir = cache_dir_for(extent, start, end, tile, cache_root)
    minx, miny, maxx, maxy = extent.bbox_4326
    lon, lat = (minx + maxx) / 2, (miny + maxy) / 2
    half_km = _extent_half_km(extent)
 
    records = discover_fn(extent.as_stac_intersects(), start, end, max_cloud)
    if tile:
        records = [r for r in records if r.tile == tile]
    # sort chronologically so the gather progress prints in date order (STAC
    # returns unsorted/newest-first; without this the log looks like it "skips"
    # early years when it is really just processing in STAC's order)
    records = sorted(records, key=lambda r: r.date)
 
    # split into cache hits (load now) and misses (read, maybe in parallel)
    to_read = []
    out: list[RawScene] = []
    for rec in records:
        path = _scene_path(cache_dir, rec.date, rec.tile)
        if os.path.exists(path):
            out.append(_load_scene(path))
            if verbose:
                print(f"  [cache hit ] {rec.date} {rec.tile}")
        else:
            to_read.append((rec, path))
 
    def _read_one(rec):
        """Read bands for one scene (I/O-bound; safe to thread)."""
        return read_scene_fn(rec, lat, lon, half_km)
 
    def _finish(rec, path, d):
        """OCM + save (kept serial) for one scene's read result."""
        bands = {b: d[b] for b in CACHE_BANDS if b in d}
        ocm_keep = None
        if compute_ocm and ocm_fn is not None and "rgn_for_ocm" in d:
            try:
                ocm_keep = ocm_fn(d["rgn_for_ocm"])
            except Exception as e:
                if verbose:
                    print(f"  [ocm skip] {rec.date}: {e}")
        rs = RawScene(date=rec.date, tile=rec.tile, cloud=rec.cloud,
                      bands=bands, scl=d.get("SCL"), ocm_keep=ocm_keep,
                      transform=d["transform"], crs=d["crs"], shape=d["shape"])
        _save_scene(path, rs)
        if verbose:
            print(f"  [cache miss] {rec.date} {rec.tile} -> saved")
        return rs
 
    if n_workers > 1 and to_read:
        # parallel READS, serial OCM+save (OCM is CPU/mem-heavy; reads are I/O)
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_read_one, rec): (rec, path) for rec, path in to_read}
            for fut in as_completed(futs):
                rec, path = futs[fut]
                try:
                    d = fut.result()
                except Exception as e:
                    if verbose:
                        print(f"  [skip] {rec.date} {rec.tile}: read failed ({e})")
                    continue
                out.append(_finish(rec, path, d))   # OCM+save serialized here
    else:
        # serial path (default)
        for rec, path in to_read:
            try:
                d = _read_one(rec)
            except Exception as e:
                if verbose:
                    print(f"  [skip] {rec.date} {rec.tile}: read failed ({e})")
                continue
            out.append(_finish(rec, path, d))
 
    out.sort(key=lambda r: r.date)
    return out
 
 
def clear_cache(extent, start, end, tile, cache_root=CACHE_ROOT_DEFAULT) -> int:
    """Delete the cache dir for a window+timeframe. Returns files removed."""
    import shutil
    d = cache_dir_for(extent, start, end, tile, cache_root)
    n = len(os.listdir(d)) if os.path.isdir(d) else 0
    shutil.rmtree(d, ignore_errors=True)
    return n