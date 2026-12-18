"""
mapping.py — reusable study-area / data-provenance maps.
 
POST-REFACTOR HOME: core/mapping.py (generic, sensor-agnostic spatial viz).
 
`study_area_map` renders a data-provenance figure that tells the "where did the
data come from and how was it sampled" story for ANY site/sensor:
  - a main panel: nested analysis windows (regional edge-fitting + local
    extraction) over the AOI, with sample points (wells) and their buffers,
    optionally over a satellite RGB backdrop;
  - a locator inset: the site's position within a wider context outline.
 
Designed for reuse across all MoorGrünFE AOIs and both optical/radar sensors —
you pass geometries in, you get a branded provenance map out.
"""
 
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
 
# brand colours (kept here so the module is self-contained; the notebook may
# override these to match a global style)
MG_GREEN = "#4A7C1F"
MG_GREEN_DARK = "#2E3D14"
MG_EARTH = "#8B5E2F"
MG_WATER = "#2E7FD8"
MG_GREY = "#5A5A5A"
MG_ACCENT = "#D98A29"   # warm accent for the local window / callouts
 
 
def _stretch(band, lo=2, hi=98):
    b = band.astype("float32")
    f = b[np.isfinite(b)]
    if f.size == 0:
        return np.zeros_like(b)
    p2, p98 = np.nanpercentile(f, [lo, hi])
    if p98 <= p2:
        return np.clip(b, 0, 1)
    return np.clip((b - p2) / (p98 - p2), 0, 1)
 
 
def _rgb_backdrop(raws, mask=None, how="median"):
    """Median RGB composite (R=B04,G=B03,B=B02) + the geo transform, for imshow."""
    from .scene_cache import RawScene  # noqa: F401  (type hint only)
    def comp(key):
        stack = []
        for r in raws:
            b = r.bands[key].astype("float32").copy()
            if mask == "ocm" and r.ocm_keep is not None:
                b = np.where(r.ocm_keep, b, np.nan)
            stack.append(b)
        arr = np.stack(stack, 0)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return (np.nanmedian(arr, 0) if how == "median" else np.nanmean(arr, 0))
    rgb = np.dstack([_stretch(comp("B04")), _stretch(comp("B03")), _stretch(comp("B02"))])
    t = raws[0].transform
    H, W = raws[0].shape
    extent = (t.c, t.c + t.a * W, t.f + t.e * H, t.f)  # (xmin,xmax,ymin,ymax)
    return rgb, extent, str(raws[0].crs)
 
 
def study_area_map(
    aoi=None, wells=None,
    center=None, regional_km: Optional[float] = None, local_km: Optional[float] = None,
    buffers_m: Sequence[float] = (100,),
    backdrop_raws=None, backdrop_mask="ocm",
    work_crs: str = "EPSG:25833",
    context_gdf=None,
    title: str = "Untersuchungsgebiet & Datenauswahl",
    labels: Optional[dict] = None,
    figsize=(11, 9), dpi=140,
):
    """
    Data-provenance map. All geometry inputs are reprojected to `work_crs`.
 
    aoi          : GeoDataFrame/GeoSeries of the AOI polygon (optional).
    wells        : GeoDataFrame of sample points (optional).
    center       : (lon, lat) for the analysis windows; if None, uses wells centroid.
    regional_km  : half-side of the regional edge-fitting window (draws a square).
    local_km     : half-side of the local extraction window (draws a square).
    buffers_m    : radii (m) to draw around each well.
    backdrop_raws: list of RawScene for a satellite RGB backdrop (optional).
    context_gdf  : wider outline (e.g. Bundesland) for the locator inset (optional).
    labels       : dict overriding German legend labels.
    """
    from .extent import Extent
    import geopandas as gpd
    from shapely.geometry import box
 
    L = {
        "aoi": "AOI (Paulinenaue)", "wells": "Grundwassermessstellen",
        "regional": "Regionales Fenster (Kantenanpassung)",
        "local": "Lokales Fenster (Extraktion)",
        "buffer": "Messstellen-Puffer", "inset": "Lage in Brandenburg",
    }
    if labels:
        L.update(labels)
 
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
 
    # --- resolve center ---
    if center is not None:
        lon, lat = center
        cpt = gpd.GeoSeries.from_xy([lon], [lat], crs="EPSG:4326").to_crs(work_crs)
        cx, cy = float(cpt.x.iloc[0]), float(cpt.y.iloc[0])
    elif wells is not None:
        wc = wells.to_crs(work_crs)
        cx, cy = float(wc.geometry.x.mean()), float(wc.geometry.y.mean())
    else:
        cx = cy = None
 
    # --- satellite backdrop ---
    if backdrop_raws:
        rgb, ext, bcrs = _rgb_backdrop(backdrop_raws, mask=backdrop_mask)
        ax.imshow(rgb, extent=ext, origin="upper", interpolation="bilinear", zorder=0)
 
    # --- regional / local windows (squares in work_crs) ---
    def _square(half_km, edgecolor, label, lw, ls="-"):
        h = half_km * 1000.0
        r = Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False,
                      edgecolor=edgecolor, lw=lw, ls=ls, zorder=4, label=label)
        ax.add_patch(r)
    if cx is not None and regional_km:
        _square(regional_km, MG_GREEN_DARK, L["regional"], 2.2)
    if cx is not None and local_km:
        _square(local_km, MG_ACCENT, L["local"], 2.2, ls="--")
 
    # --- AOI polygon ---
    if aoi is not None:
        a = aoi.to_crs(work_crs) if hasattr(aoi, "to_crs") else aoi
        a.boundary.plot(ax=ax, color=MG_GREEN, lw=2.5, zorder=5)
        a.plot(ax=ax, color=MG_GREEN, alpha=0.12, zorder=3)
 
    # --- wells + buffers ---
    if wells is not None:
        wc = wells.to_crs(work_crs)
        for rad in buffers_m:
            for geom in wc.geometry:
                ax.add_patch(Circle((geom.x, geom.y), rad, fill=False,
                                     edgecolor=MG_WATER, lw=0.9, alpha=0.7, zorder=6))
        ax.scatter(wc.geometry.x, wc.geometry.y, s=45, c=MG_WATER,
                   edgecolor="white", lw=1.2, zorder=7)
 
    # --- framing: zoom to local window (or wells) with margin ---
    if cx is not None and local_km:
        m = local_km * 1000.0 * 1.4
        ax.set_xlim(cx - m, cx + m); ax.set_ylim(cy - m, cy + m)
    elif wells is not None:
        wc = wells.to_crs(work_crs)
        bx = wc.total_bounds; pad = 400
        ax.set_xlim(bx[0] - pad, bx[2] + pad); ax.set_ylim(bx[1] - pad, bx[3] + pad)
    ax.set_aspect("equal")
 
    ax.set_xlabel("Ostwert [m] · " + work_crs, fontsize=10)
    ax.set_ylabel("Nordwert [m]", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", color=MG_GREEN_DARK)
    ax.ticklabel_format(style="plain")
 
    # --- legend (custom handles so it reads cleanly) ---
    handles = []
    if regional_km:
        handles.append(Line2D([0], [0], color=MG_GREEN_DARK, lw=2.2, label=L["regional"]))
    if local_km:
        handles.append(Line2D([0], [0], color=MG_ACCENT, lw=2.2, ls="--", label=L["local"]))
    if aoi is not None:
        handles.append(Line2D([0], [0], color=MG_GREEN, lw=2.5, label=L["aoi"]))
    if wells is not None:
        handles.append(Line2D([0], [0], marker="o", color="none",
                              markerfacecolor=MG_WATER, markeredgecolor="white",
                              markersize=8, label=L["wells"]))
        handles.append(Line2D([0], [0], color=MG_WATER, lw=0.9,
                              label=f"{L['buffer']} ({', '.join(str(int(b))+' m' for b in buffers_m)})"))
    ax.legend(handles=handles, loc="upper right", framealpha=0.92, fontsize=9)
 
    # --- locator inset ---
    if context_gdf is not None and cx is not None:
        axins = ax.inset_axes([0.02, 0.02, 0.28, 0.28])
        ctx = context_gdf.to_crs(work_crs)
        ctx.boundary.plot(ax=axins, color=MG_GREY, lw=0.8)
        ctx.plot(ax=axins, color=MG_GREEN, alpha=0.08)
        axins.scatter([cx], [cy], s=40, marker="*", c=MG_ACCENT,
                      edgecolor=MG_GREEN_DARK, lw=0.6, zorder=5)
        axins.set_title(L["inset"], fontsize=8, color=MG_GREEN_DARK)
        axins.set_xticks([]); axins.set_yticks([])
        for s in axins.spines.values():
            s.set_edgecolor(MG_GREY)
 
    fig.tight_layout()
    return fig, ax
 
 
def study_area_map_2panel(
    aoi=None, wells=None, center=None,
    regional_km: float = 10.0, local_km: float = 2.0,
    buffers_m: Sequence[float] = (100,),
    regional_raws=None, local_raws=None, backdrop_mask="ocm",
    work_crs: str = "EPSG:25833",
    context_gdf=None,
    regional_box: bool = True,
    suptitle: str = "Paulinenaue - Datenauswahl & Extraktion",
    caption: Optional[str] = None,
    labels: Optional[dict] = None,
    figsize=(15, 7.5), dpi=140,
):
    """
    Two-panel data-provenance map with zoom leader-lines:
      (a) regional context — the regional edge-fitting window, with a box marking
          the local extraction window;
      (b) local detail — AOI, sample points (wells) and their buffers.
    Dashed leader lines connect the box in (a) to the corners of (b), so (b)
    reads as a magnification; (b) carries its y axis on the right so the lines
    cross no tick labels. A locator inset (context_gdf) sits in panel (a).
 
    regional_raws / local_raws : RawScene lists for the two satellite backdrops
        (gather a ~regional_km window and a ~local_km window respectively).
    regional_box : draw the regional edge-fitting window in (a); False where the
        notebook has no edge fitting.
 
    Adapts the ConnectionPatch zoom-indicator technique to a UTM/imshow layout.
    """
    from matplotlib.patches import ConnectionPatch
    import geopandas as gpd
 
    L = {
        "aoi": "AOI (Paulinenaue)", "wells": "Grundwassermessstellen",
        "regional": "Regionales Fenster\n(Kantenanpassung)",
        "local": "Lokales Fenster (Extraktion)",
        "buffer": "Messstellen-Puffer", "inset": "Lage in Brandenburg",
        "panel_a": "(a) Regionaler Kontext",
        "panel_b": "(b) Lokale Extraktion",
    }
    if labels:
        L.update(labels)
 
    fig, (axA, axB) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
 
    # resolve center in work_crs
    if center is not None:
        lon, lat = center
        cpt = gpd.GeoSeries.from_xy([lon], [lat], crs="EPSG:4326").to_crs(work_crs)
        cx, cy = float(cpt.x.iloc[0]), float(cpt.y.iloc[0])
    else:
        wc = wells.to_crs(work_crs)
        cx, cy = float(wc.geometry.x.mean()), float(wc.geometry.y.mean())
 
    def _draw_backdrop(ax, raws):
        if raws:
            rgb, ext, _ = _rgb_backdrop(raws, mask=backdrop_mask)
            ax.imshow(rgb, extent=ext, origin="upper", interpolation="bilinear", zorder=0)
 
    def _draw_aoi(ax, lw=2.0, fill=True):
        if aoi is not None:
            import matplotlib.patheffects as _pe2
            a = aoi.to_crs(work_crs) if hasattr(aoi, "to_crs") else aoi
            b = a.boundary.plot(ax=ax, color="#B5E24F", lw=lw, zorder=5)
            # white halo so the AOI outline reads over dark/bright satellite alike
            for line in ax.get_lines()[-1:]:
                line.set_path_effects([_pe2.withStroke(linewidth=lw + 1.6,
                                                       foreground="#1E3A0A")])
            if fill:
                a.plot(ax=ax, color="#B5E24F", alpha=0.15, zorder=3)
 
    # ---- PANEL A: regional context ----
    _draw_backdrop(axA, regional_raws)
    _draw_aoi(axA, lw=1.5, fill=True)
    hr = regional_km * 1000.0
    if regional_box:
        axA.add_patch(Rectangle((cx - hr, cy - hr), 2 * hr, 2 * hr, fill=False,
                                edgecolor=MG_GREEN_DARK, lw=2.2, zorder=4))
    # local-window box (this is what the leader lines point from) — high-contrast
    import matplotlib.patheffects as _pe
    hl = local_km * 1000.0
    lx0, ly0, lx1, ly1 = cx - hl, cy - hl, cx + hl, cy + hl
    _box = Rectangle((lx0, ly0), 2 * hl, 2 * hl, fill=False,
                     edgecolor="black", lw=2.0, zorder=6)
    _box.set_path_effects([_pe.withStroke(linewidth=3.4, foreground="white")])
    axA.add_patch(_box)
    if wells is not None:
        wc = wells.to_crs(work_crs)
        axA.scatter(wc.geometry.x, wc.geometry.y, s=10, c=MG_WATER,
                    edgecolor="white", lw=0.4, zorder=7)
    m = regional_km * 1000.0 * 1.05
    axA.set_xlim(cx - m, cx + m); axA.set_ylim(cy - m, cy + m)
    axA.set_aspect("equal")
    axA.set_title(L["panel_a"], fontsize=12, fontweight="bold", color=MG_GREEN_DARK,
                  loc="left")
    axA.set_xlabel("Ostwert [m]", fontsize=9); axA.set_ylabel("Nordwert [m]", fontsize=9)
    axA.ticklabel_format(style="plain", useOffset=False)
    axA.tick_params(labelsize=8)
 
    # ---- PANEL B: local detail ----
    _draw_backdrop(axB, local_raws)
    _draw_aoi(axB, lw=2.5, fill=True)
    if wells is not None:
        wc = wells.to_crs(work_crs)
        for rad in buffers_m:
            for geom in wc.geometry:
                axB.add_patch(Circle((geom.x, geom.y), rad, fill=False,
                                     edgecolor=MG_WATER, lw=1.0, alpha=0.75, zorder=6))
        axB.scatter(wc.geometry.x, wc.geometry.y, s=55, c=MG_WATER,
                    edgecolor="white", lw=1.3, zorder=7)
    mb = local_km * 1000.0 * 1.05
    axB.set_xlim(cx - mb, cx + mb); axB.set_ylim(cy - mb, cy + mb)
    axB.set_aspect("equal")
    axB.set_title(L["panel_b"], fontsize=12, fontweight="bold", color=MG_GREEN_DARK,
                  loc="left")
    axB.set_xlabel("Ostwert [m]", fontsize=9); axB.set_ylabel("Nordwert [m]", fontsize=9)
    axB.ticklabel_format(style="plain", useOffset=False)
    # y ticks and label on the right: the leader lines enter (b) from the left
    axB.yaxis.tick_right(); axB.yaxis.set_label_position("right")
    axB.tick_params(labelsize=8)
 
    # ---- zoom leader lines: local box (panel A) -> panel B corners ----
    # high-contrast: a white halo under a coloured dashed line so they read over
    # the dark satellite backdrop
    import matplotlib.patheffects as pe
    for xy_box, xy_child in [((lx1, ly1), (0, 1)), ((lx1, ly0), (0, 0))]:
        con = ConnectionPatch(
            xyA=xy_box, coordsA=axA.transData,
            xyB=xy_child, coordsB=axB.transAxes,
            color="black", lw=1.6, linestyle=(0, (5, 3)), zorder=15,
        )
        con.set_annotation_clip(False)
        con.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])
        fig.add_artist(con)
 
    # ---- locator inset in panel A (upper-left, clear of the data) ----
    if context_gdf is not None:
        axins = axA.inset_axes([0.022, 0.651, 0.30, 0.34])
        ctx = context_gdf.to_crs(work_crs)
        ctx.plot(ax=axins, color="#EDEDE3", edgecolor=MG_GREY, lw=0.9, zorder=1)
        axins.scatter([cx], [cy], s=70, marker="s", c="none",
                      edgecolor=MG_GREEN_DARK, lw=1.8, zorder=5)
        axins.set_xticks([]); axins.set_yticks([])
        axins.set_facecolor("white")
        for s in axins.spines.values():
            s.set_edgecolor(MG_GREY); s.set_linewidth(0.8)
        # label as an x-axis caption (does not overlap the polygon)
        axins.set_xlabel(L["inset"], fontsize=7.5, color=MG_GREEN_DARK, labelpad=2)
        # white halo: the caption sits on the satellite backdrop
        axins.xaxis.label.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])
        axins.set_ylabel("")   # no automatic CRS axis label beside the locator
 
    # ---- legend (only what isn't self-evident from the panels) ----
    handles = [
        Line2D([0], [0], color="#B5E24F", lw=2.5, label=L["aoi"]),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MG_WATER,
               markeredgecolor="white", markersize=8, label=L["wells"]),
        Line2D([0], [0], color=MG_WATER, lw=1.0,
               label=f"{L['buffer']} ({', '.join(str(int(b))+' m' for b in buffers_m)})"),
    ]
    axB.legend(handles=handles, loc="upper left", framealpha=0.92, fontsize=8)
 
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", color=MG_GREEN_DARK, y=0.99)
    # leave room at the bottom for the caption so it clears the x-axis labels
    fig.subplots_adjust(bottom=0.16, top=0.90, wspace=0.18)
    if caption:
        fig.text(0.5, 0.03, caption, ha="center", va="bottom",
                 fontsize=7.5, color=MG_GREY, wrap=True)
    return fig, (axA, axB)