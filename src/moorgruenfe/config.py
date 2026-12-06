"""
config.py — shared, NON-SECRET environment constants for the MoorGrünFE pipeline.
 
One authoritative home for "where things live" values that multiple modules use:
STAC endpoint, S3 endpoints, bucket name, the EODATA mount path.
 
WHAT DOES NOT BELONG HERE
-------------------------
- Secrets. Access keys live ONLY in ~/.aws/credentials (chmod 600, outside git).
  This file is committed to git and must never contain a credential.
- Sensor domain knowledge (SCL classes, the Baseline-04.00 DN offset, band
  quantization). Those live with the sensor's reader (e.g. readers/sentinel2.py).
- Workflow parameters (e.g. OPTRAM bands, edge percentiles). Those live with
  their workflow module under workflows/.
 
The rule: config.py = "where and which fixed endpoints/paths", nothing else.
"""
 
from __future__ import annotations
 
# --- STAC discovery ---------------------------------------------------------
# Copernicus Data Space Ecosystem STAC API (public; no auth to search).
CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1"
 
# --- Object storage endpoints ----------------------------------------------
# Your own bucket (read/write your outputs). Region fra1-3.
S3_ENDPOINT_OWN = "https://s3.fra1-3.cloudferro.com"
# The EODATA archive (read satellite data over S3, if not using the mount).
S3_ENDPOINT_EODATA = "https://eodata.cloudferro.com"
 
# Your object-storage bucket name.
BUCKET = "moorgruenfe"
 
# --- Local EODATA mount -----------------------------------------------------
# The archive is also mounted read-only on the VM at this path. STAC returns
# s3://eodata/... hrefs which map 1:1 onto this mount (and onto /vsis3/eodata/).
EODATA_MOUNT = "/eodata"
 
# Credential profiles in ~/.aws/credentials (names only — NOT the secrets):
#   [default] -> your bucket (EC2 keys)   [eodata] -> the archive
AWS_PROFILE_OWN = "default"
AWS_PROFILE_EODATA = "eodata"