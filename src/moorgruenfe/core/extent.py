"""
extent.py — a flexible, CRS-aware spatial extent for the MoorGrünFE pipeline.
 
One primitive that represents "an area of interest" however you choose to
specify it, and knows how to turn itself into what discovery (STAC, lon/lat)
and reading (pixels, UTM) each need. Used for BOTH the regional edge-fitting
window and the local extraction window, independently.
 
Construct it any of these ways:
    Extent.from_point(lon, lat, half_km, shape="square"|"circle")
    Extent.from_bbox(minx, miny, maxx, maxy, crs="EPSG:4326")
    Extent.from_geometry(geom, crs)            # shapely geometry
    Extent.from_geofile(path, layer=None)      # GeoPackage / GeoParquet
 
Then ask it for what you need:
    ext.bbox_4326          -> (minx,miny,maxx,maxy) in lon/lat, for STAC search
    ext.geometry_4326      -> shapely geometry in lon/lat, for STAC 'intersects'
    ext.geometry_utm(crs)  -> shapely geometry in a target UTM CRS, for pixels
    ext.tiles(...)         -> which S2 MGRS tiles it intersects (tile-awareness)
 
Design notes:
  - CRS is explicit and conversions happen on demand (prevents CRS bugs).
  - A point extent is a SQUARE by default; shape="circle" gives a true radius
    (a buffered point) — corners excluded. Square is simpler/faster and fine for
    regional edge-fitting; circle matches literature well-buffers.
  - Reading can use the bounding box (clip=False) or the true polygon (clip=True).
"""
 
from __future__ import annotations
import math
import warnings
from dataclasses import dataclass, field
from typing import Optional
 
from shapely.geometry import box, Point, shape as shapely_shape, mapping
from shapely.ops import transform as shapely_transform
import pyproj
 
WGS84 = "EPSG:4326"
# Default working CRS for point/bbox windows: match the Sentinel-2 data grid
# (ETRS89 / UTM 33N) so windows align exactly with the pixels (no ~1 m offset
# from using the WGS84-UTM equivalent EPSG:32633).
DEFAULT_WORK_CRS = "EPSG:25833"
 
 
def _transformer(src_crs: str, dst_crs: str):
    """A cached-ish pyproj transformer callable for shapely.ops.transform."""
    tf = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return lambda x, y, z=None: tf.transform(x, y)
 
 
@dataclass
class Extent:
    """
    A spatial extent with an explicit CRS. Prefer the classmethod constructors
    over building this directly.
 
    Attributes:
      geometry : a shapely geometry (polygon/point-buffer) in `crs`
      crs      : the CRS string of `geometry` (e.g. "EPSG:25833" or "EPSG:4326")
      clip     : if True, pixel reads should mask to the true polygon; if False,
                 use the bounding box only (simpler, default).
    """
    geometry: object
    crs: str
    clip: bool = False
 
    # ---- constructors ------------------------------------------------------
    @classmethod
    def from_point(cls, lon: float, lat: float, half_km: float,
                   shape: str = "square", clip: Optional[bool] = None,
                   work_crs: str = DEFAULT_WORK_CRS) -> "Extent":
        """
        Build an extent centered on a lon/lat point.
 
        shape="square": a 2*half_km box (in metres) around the point.
        shape="circle": a disc of radius half_km (in km) around the point.
 
        The window geometry is built in `work_crs` (default EPSG:25833, the S2
        data grid) so the metre-based size is accurate AND the window aligns with
        the pixel grid. (STAC queries convert to 4326 on demand.)
        """
        to_work = _transformer(WGS84, work_crs)
        cx, cy = to_work(lon, lat)
        half_m = half_km * 1000.0
        if shape == "circle":
            geom = Point(cx, cy).buffer(half_m)
            default_clip = True     # a circle only makes sense clipped
        elif shape == "square":
            geom = box(cx - half_m, cy - half_m, cx + half_m, cy + half_m)
            default_clip = False
        else:
            raise ValueError(f"shape must be 'square' or 'circle', got {shape!r}")
        return cls(geometry=geom, crs=work_crs,
                   clip=default_clip if clip is None else clip)
 
    @classmethod
    def from_bbox(cls, minx: float, miny: float, maxx: float, maxy: float,
                  crs: str = WGS84, clip: bool = False) -> "Extent":
        """Build from an explicit bounding box in the given CRS (default lon/lat)."""
        return cls(geometry=box(minx, miny, maxx, maxy), crs=crs, clip=clip)
 
    @classmethod
    def from_geometry(cls, geom, crs: str, clip: bool = True) -> "Extent":
        """Build from a shapely geometry (or GeoJSON-like mapping) + its CRS."""
        if isinstance(geom, dict):
            geom = shapely_shape(geom)
        return cls(geometry=geom, crs=crs, clip=clip)
 
    @classmethod
    def from_geofile(cls, path: str, layer: Optional[str] = None,
                     clip: bool = True, dissolve: bool = True) -> "Extent":
        """
        Build from a vector file (GeoPackage, GeoParquet, ...). Uses the union of
        all features (dissolve=True) as the extent geometry, in the file's CRS.
        """
        import geopandas as gpd
        if str(path).endswith(".parquet"):
            gdf = gpd.read_parquet(path)
        else:
            gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
        if gdf.crs is None:
            raise ValueError(f"{path} has no CRS; cannot build an Extent safely.")
        geom = gdf.geometry.union_all() if dissolve else gdf.geometry.iloc[0]
        # normalize CRS to a clean "EPSG:xxxx" string when possible (avoids the
        # giant PROJJSON blob in repr; keeps downstream comparisons simple)
        epsg = gdf.crs.to_epsg()
        crs_str = f"EPSG:{epsg}" if epsg else str(gdf.crs)
        return cls(geometry=geom, crs=crs_str, clip=clip)
 
    # ---- conversions -------------------------------------------------------
    @property
    def geometry_4326(self):
        """Extent geometry reprojected to lon/lat (for STAC 'intersects')."""
        if str(self.crs).upper() in ("EPSG:4326", WGS84):
            return self.geometry
        return shapely_transform(_transformer(self.crs, WGS84), self.geometry)
 
    @property
    def bbox_4326(self) -> tuple:
        """(minx, miny, maxx, maxy) in lon/lat — for STAC bbox search."""
        return tuple(self.geometry_4326.bounds)
 
    def geometry_in(self, dst_crs: str):
        """Extent geometry reprojected to an arbitrary target CRS (for pixels)."""
        if str(self.crs).upper() == str(dst_crs).upper():
            return self.geometry
        return shapely_transform(_transformer(self.crs, dst_crs), self.geometry)
 
    def bounds_in(self, dst_crs: str) -> tuple:
        """(minx,miny,maxx,maxy) in the target CRS (for a rasterio read window)."""
        return tuple(self.geometry_in(dst_crs).bounds)
 
    def as_stac_intersects(self) -> dict:
        """GeoJSON mapping in lon/lat for STAC `intersects=`."""
        return mapping(self.geometry_4326)
 
    # ---- tile awareness ----------------------------------------------------
    def tiles(self, grid_gdf=None) -> list:
        """
        Which S2 MGRS tiles this extent intersects.
 
        If `grid_gdf` (a GeoDataFrame of the S2 tiling grid, cols incl. a tile id)
        is provided, returns the intersecting tile ids. Without a grid file we
        cannot enumerate tiles, so returns [] and the caller relies on discovery.
        """
        if grid_gdf is None:
            return []
        import geopandas as gpd
        g4326 = self.geometry_4326
        hits = grid_gdf[grid_gdf.intersects(g4326)]
        # try common tile-id column names
        for col in ("Name", "name", "tile", "MGRS", "mgrs"):
            if col in hits.columns:
                return sorted(hits[col].tolist())
        return sorted(hits.index.tolist())
 
    def warn_if_multitile(self, tile_ids: list, fitting_on: str) -> None:
        """
        Emit a warning if the extent spans more than the single tile being used,
        so a truncated regional window is never SILENT.
        """
        others = [t for t in tile_ids if t != fitting_on]
        if others:
            warnings.warn(
                f"Extent intersects tiles {tile_ids}; fitting/reading on "
                f"'{fitting_on}' only — the window is clipped to that tile. "
                f"Multi-tile mosaicking is not yet implemented.",
                stacklevel=2,
            )
 
 
def _utm_crs_for(lon: float, lat: float) -> str:
    """Return the EPSG string of the UTM zone containing (lon, lat)."""
    zone = int(math.floor((lon + 180) / 6) % 60) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"