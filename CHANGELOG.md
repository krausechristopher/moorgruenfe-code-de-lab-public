# Changelog

## 0.2.0 – 2026-12-18

- Worked example evapotranspiration (Landsat, CLMS) and depth to groundwater, Paulinenaue: now
  reviewed. Introduction with the current state from Frank et al. (2025), added explanations,
  values stated in the text computed in the notebook (tables 2, 3 and 5), list of abbreviations,
  references checked, overview map with source credits.
- Worked example Sentinel-2 OPTRAM: subtitle "Optical Trapezoid Model", map caption with source
  credits as in the ETa notebook, alt text for logo and scheme, unused imports removed.
- Overview map `mapping.study_area_map_2panel`: new keyword `regional_box` (default `True`); axes
  without offset; panel (b) with its y axis ("Nordwert [m]") on the right; locator caption with a
  white halo. `mapping.study_area_map`: default labels "AOI (Paulinenaue)" and
  "Messstellen-Puffer".
- pixi: maintainer tasks removed (they called an unpublished script); environment and lock file
  unchanged.
- Logo and scheme PNGs no longer executable (file mode 644).
- Licence: MIT for the code, CC BY 4.0 for notebooks, HTML exports, figures and text; third-party
  material excluded (`LICENSE`).
- `CITATION.cff`: version, date, licence.

## 0.1.0 – 2026-12-06

First public release.

- Package `moorgruenfe`: Sentinel-2 L2A search (CDSE STAC), reading from EODATA (mount or S3),
  scene cache, cloud mask (OmniCloudMask), indices, OPTRAM trapezoid, workflows and figures.
- Worked example Sentinel-2 OPTRAM, Paulinenaue (reviewed), with HTML export.
- Worked example evapotranspiration (Landsat, CLMS) and depth to groundwater, Paulinenaue
  (preliminary), with HTML export.
- pixi environment (linux-64, Python 3.14) with lock file.
