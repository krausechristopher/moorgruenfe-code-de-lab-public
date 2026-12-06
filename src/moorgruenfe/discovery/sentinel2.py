"""
discovery.py — STAC-based scene discovery for the MoorGrünFE pipeline.
 
Replaces the slow, tile-guessing filesystem walk with a single cloud-filtered
query against the Copernicus Data Space Ecosystem (CDSE) STAC catalog.
 
Why STAC
--------
- One query by geometry + date + cloud cover, instead of crawling /eodata.
- No MGRS tile guessing: you pass an AOI geometry, STAC returns intersecting scenes.
- Cloud filtering happens server-side (eo:cloud_cover), so cloudy scenes never
  reach your pipeline.
 
Read path (Option A)
--------------------
CDSE STAC items carry an `alternate.s3` asset href that is the *CloudFerro*
`/eodata/...` path (storage:platform = CLOUDFERRO). Since this VM lives inside
CloudFerro, we discover via STAC but READ locally from /eodata (fast, no egress).
This module returns that local path on each scene, ready for the existing reader.
 
Usage
-----
    from moorgruenfe.discovery import search_s2_l2a
 
    scenes = search_s2_l2a(
        lon=12.7335, lat=52.6916,       # or pass an AOI geometry
        start="2024-06-01", end="2024-08-31",
        max_cloud=20,
    )
    for s in scenes:
        print(s.datetime, s.tile, s.cloud, s.eodata_path)
"""
 
from __future__ import annotations
import datetime as dt
import time
from dataclasses import dataclass
from typing import Optional
 
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO
from urllib3 import Retry
 
from ..config import CDSE_STAC_URL, EODATA_MOUNT
 
COLLECTION_S2_L2A = "sentinel-2-l2a"
 
 
def _disco_cache_key(collection, start, end, max_cloud, spatial) -> str:
    """Stable hash of the query params for the discovery-list cache filename."""
    import hashlib, json
    payload = json.dumps({"c": collection, "s": start, "e": end,
                          "cloud": max_cloud, "sp": spatial}, sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()[:12]
 
 
def _save_disco(path, records) -> None:
    """Serialize the essential SceneRecord fields (not the pystac Item)."""
    import json
    rows = [{
        "id": r.id, "datetime": r.datetime.isoformat(), "tile": r.tile,
        "cloud": r.cloud, "assets": r.assets, "safe_dir": r.safe_dir,
        "bbox": list(r.bbox),
    } for r in records]
    with open(path, "w") as f:
        json.dump(rows, f)
 
 
def _load_disco(path) -> list["SceneRecord"]:
    """Reconstruct SceneRecords from cache (stac_item=None; reader uses .assets)."""
    import json
    with open(path) as f:
        rows = json.load(f)
    out = []
    for d in rows:
        out.append(SceneRecord(
            id=d["id"], datetime=dt.datetime.fromisoformat(d["datetime"]),
            tile=d["tile"], cloud=d["cloud"], assets=d["assets"],
            safe_dir=d["safe_dir"], bbox=tuple(d["bbox"]), stac_item=None,
        ))
    out.sort(key=lambda r: r.datetime)
    return out
 
 
def _open_client(stac_url: str) -> Client:
    """
    Open a STAC client with retry + exponential backoff on rate limits.
 
    The CDSE endpoint has a WAF that returns 429 "Rate limit exceeded" when
    paginating large (multi-year) queries too fast. A Retry with backoff spaces
    out the requests so pagination completes without tripping the throttle.
    - total=8 retries, backoff_factor=2 -> waits 2,4,8,16... s between retries
    - status_forcelist includes 429 (rate limit) and 5xx (transient server)
    - allowed_methods=None so GET/POST (STAC search uses POST) are both retried
 
    StacApiIO's retry API varies across pystac_client versions, so we try the
    supported constructions in order and fall back to a plain client.
    """
    retry = Retry(
        total=8,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=None,
    )
    # newer pystac_client: StacApiIO(max_retries=Retry(...))
    try:
        stac_io = StacApiIO(max_retries=retry)
        return Client.open(stac_url, stac_io=stac_io)
    except TypeError:
        pass
    # some versions: build StacApiIO then mount a retry adapter on its session
    try:
        from requests.adapters import HTTPAdapter
        stac_io = StacApiIO()
        adapter = HTTPAdapter(max_retries=retry)
        stac_io.session.mount("https://", adapter)
        stac_io.session.mount("http://", adapter)
        return Client.open(stac_url, stac_io=stac_io)
    except Exception:
        pass
    # last resort: plain client (no retry) — better than crashing
    return Client.open(stac_url)
 
 
@dataclass
class SceneRecord:
    """
    One discovered scene. `assets` maps asset keys (e.g. 'B04_10m', 'SCL_20m')
    to their CloudFerro /eodata paths — feed these straight to the reader, no
    globbing needed. `safe_dir` is the .SAFE directory (derived) for reference.
    """
    id: str
    datetime: dt.datetime
    tile: str                 # MGRS tile, e.g. "T33UUU"
    cloud: float              # eo:cloud_cover (%)
    assets: dict              # {asset_key: /eodata/... .jp2 path}
    safe_dir: str             # /eodata/... .SAFE directory
    bbox: tuple               # (minx, miny, maxx, maxy) in lon/lat
    stac_item: object         # the raw pystac Item
 
    @property
    def date(self) -> dt.date:
        return self.datetime.date()
 
    def band(self, key: str, mode: str = "mount") -> str:
        """
        Return the path for an asset key in the requested form:
          - 'mount'  -> /eodata/...            (s3fs mount; simple)
          - 'vsis3'  -> /vsis3/eodata/...      (GDAL fast path)
        e.g. scene.band('B04_10m', 'vsis3')
        """
        p = self.assets[key]                       # /eodata/....jp2
        if mode == "vsis3":
            return p.replace(EODATA_MOUNT, "/vsis3/eodata", 1)
        return p
 
 
def _s3uri_to_eodata(href: str) -> Optional[str]:
    """
    Convert a STAC asset href to a local CloudFerro /eodata path.
    CDSE band assets use hrefs like 's3://eodata/Sentinel-2/...'.
    We map that to the local mount path '/eodata/Sentinel-2/...'.
    """
    if not href:
        return None
    if href.startswith("s3://eodata/"):
        return "/" + href[len("s3://"):]          # -> /eodata/...
    if href.startswith("/eodata"):
        return href
    return None
 
 
def _extract_assets(item) -> tuple:
    """
    Build {asset_key: /eodata path} for all band/mask assets whose href is an
    s3://eodata/... URI, and derive the .SAFE directory. Returns (assets, safe_dir).
    """
    assets = {}
    safe_dir = ""
    for key, asset in item.assets.items():
        href = getattr(asset, "href", "") or ""
        local = _s3uri_to_eodata(href)
        if local:
            assets[key] = local
            if not safe_dir and ".SAFE/" in local:
                safe_dir = local.split(".SAFE/")[0] + ".SAFE"
    return assets, safe_dir
 
 
def _point_to_bbox(lon: float, lat: float, half_km: float) -> list:
    """Small lon/lat bbox around a point (approx; fine for intersects queries)."""
    import math
    dlat = half_km / 111.0
    dlon = half_km / (111.0 * math.cos(math.radians(lat)))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
 
 
def search_s2_l2a(
    start: str,
    end: str,
    lon: Optional[float] = None,
    lat: Optional[float] = None,
    half_km: float = 2.5,
    geometry: Optional[dict] = None,
    max_cloud: float = 20.0,
    max_items: Optional[int] = None,
    stac_url: str = CDSE_STAC_URL,
    cache_discovery: bool = True,
    disco_cache_dir: str = "/data/scratch/disco_cache",
) -> list[SceneRecord]:
    """
    Search Sentinel-2 L2A over an area and date range, filtered by cloud cover.
 
    Provide EITHER a point (`lon`, `lat`, with `half_km` buffer) OR a GeoJSON
    `geometry` dict (polygon of your real AOI — drop in later).
 
    max_items=None (default) returns ALL matching scenes — important for
    multi-year queries. STAC returns newest-first, so a finite cap silently
    truncates older scenes (an 11-year query capped at 200 would drop everything
    before the most recent ~200 items). Set a cap only for quick tests.
 
    cache_discovery=True caches the RESULT LIST (dates, tiles, asset paths) to
    disk keyed by the query params. A scene list is tiny and changes rarely, so
    repeated calls (regional+local windows, re-runs, sweeps) reuse the cached
    list instead of re-querying STAC — eliminating repeated pagination and WAF
    exposure. The cached list omits the pystac Item (the reader only uses
    .assets), so reads work identically. Delete the cache dir to force a refresh
    (e.g. to pick up newly acquired scenes).
 
    Returns SceneRecords sorted by date, each carrying the CloudFerro /eodata
    path for local reading.
    """
    import os
    if geometry is None:
        if lon is None or lat is None:
            raise ValueError("Provide either geometry= or both lon= and lat=.")
        bbox = _point_to_bbox(lon, lat, half_km)
        spatial = {"bbox": bbox}
    else:
        spatial = {"intersects": geometry}
 
    # discovery-list cache: reuse the scene list if we've queried this before
    cache_path = None
    if cache_discovery:
        os.makedirs(disco_cache_dir, exist_ok=True)
        key = _disco_cache_key(COLLECTION_S2_L2A, start, end, max_cloud, spatial)
        cache_path = os.path.join(disco_cache_dir, f"s2_{key}.json")
        if os.path.exists(cache_path):
            try:
                return _load_disco(cache_path)
            except Exception:
                pass   # corrupt cache -> fall through to a fresh query
 
    client = _open_client(stac_url)
    search = client.search(
        collections=[COLLECTION_S2_L2A],
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lte": max_cloud}},
        max_items=max_items,
        limit=100,          # items per page; pagination fetches all pages
        **spatial,
    )
 
    records: list[SceneRecord] = []
    for item in search.items():
        props = item.properties
        cloud = float(props.get("eo:cloud_cover", -1))
        # MGRS tile: CDSE exposes it as 'grid:code' like "MGRS-33UUU" or a tile field
        tile = (
            props.get("grid:code", "")
            or props.get("s2:mgrs_tile", "")
            or props.get("mgrs:grid_square", "")
        )
        tile = str(tile).replace("MGRS-", "T") if tile else "?"
        # datetime
        when = props.get("datetime") or props.get("start_datetime")
        when_dt = dt.datetime.fromisoformat(when.replace("Z", "+00:00"))
        assets, safe_dir = _extract_assets(item)
 
        records.append(SceneRecord(
            id=item.id,
            datetime=when_dt,
            tile=tile,
            cloud=cloud,
            assets=assets,
            safe_dir=safe_dir,
            bbox=tuple(item.bbox) if item.bbox else (),
            stac_item=item,
        ))
 
    records.sort(key=lambda r: r.datetime)
    if cache_path is not None:
        try:
            _save_disco(cache_path, records)
        except Exception:
            pass   # caching is best-effort; never fail the query over it
    return records
 
 
def has_bands(record: "SceneRecord", required: list[str]) -> bool:
    """
    True if a scene provides all the asset keys a workflow needs.
 
    Band requirements are WORKFLOW knowledge, not discovery knowledge — each
    workflow passes its OWN list, e.g.
        has_bands(scene, ["B04_10m", "B08_10m", "B11_20m", "SCL_20m"])  # OPTRAM
        has_bands(scene, ["B8A_20m", "B11_20m", "B12_20m"])            # a SWIR index
    Discovery stays agnostic about which bands matter to whom.
    """
    return all(b in record.assets for b in required)
 
 
def summarize(records: list["SceneRecord"]) -> None:
    """Compact table of discovered scenes — reports availability, judges nothing."""
    print(f"{len(records)} scenes")
    for r in records:
        print(f"  {r.date}  {r.tile:8s}  cloud={r.cloud:5.1f}%  {len(r.assets)} assets")