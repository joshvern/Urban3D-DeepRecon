# NYS GIS Integration Spec for Urban3D-DeepRecon

## 1. Overview

This document describes a small Python API (`nysgis_api.py`) that integrates **New York State GIS** services into the Urban3D-DeepRecon project.

The API lets you go from:

* **Address → (x, y)** via NYS geocoder
* **(x, y) → LiDAR tile** in **NYC Topobathymetric 2017** (LAS index)
* **Tile ID →**

  * **LiDAR LAS** file (NYC Topobathy 2017)
  * **Orthoimagery ZIP** (NYC 2024 ortho tiles)
  * **Optional WMS GetMap URL** for dynamic imagery

This lets the repo fetch **matching LiDAR + ortho tiles** for an arbitrary NYC address and plug them into the existing segmentation + reconstruction pipeline.

---

## 2. External Data Sources

We rely on the following NYS / NYC data services:

### 2.1 LAS Tile Index (Vector)

ArcGIS REST (vector LAS indexes):

* Base:

  * `https://orthos.its.ny.gov/arcgis/rest/services/vector/las_indexes/MapServer/`
* NYC Topobathymetric 2017 (index layer, via FeatureServer):

  * `https://elevation.its.ny.gov/arcgis/rest/services/LAS_Indexes/FeatureServer/10`
  * Layer 10 = *“NYC – Topobathymetric 2017”* (polygon index of LAS tiles)

The tile features include attributes such as:

* `FILENAME` (e.g. `992175.las`)
* `DIRECT_DL` (direct download URL for LAS file)
* `FTP_PATH`, `COLLECTION`, `LAS_GB`, etc.

### 2.2 LiDAR Tiles (LAS)

Direct LAS tile files:

* Base URL:

  * `https://gisdata.ny.gov/elevation/LIDAR/NYC_TopoBathymetric2017`
* Example tile:

  * `https://gisdata.ny.gov/elevation/LIDAR/NYC_TopoBathymetric2017/992175.las`

The LAS filenames match the `FILENAME` field in the LAS index.

### 2.3 Orthoimagery Tiles (2024 NYC)

Static tile downloads (ZIP of GeoTIFF tiles):

* Base URL:

  * `https://gisdata.ny.gov/ortho/nysdop12/new_york_city/spcs/tiles`
* Example tile:

  * `https://gisdata.ny.gov/ortho/nysdop12/new_york_city/spcs/tiles/992175.zip`

The ortho tile ID (`992175`) is shared with the LAS tile ID.

### 2.4 Orthoimagery WMS (2024)

ArcGIS WMS service for 2024 orthos:

* `https://orthos.its.ny.gov/arcgis/rest/services/wms/2024/MapServer/WMSServer`

Used for on-the-fly raster tiles (e.g. dynamic bounding boxes / resolutions) via WMS `GetMap` calls.

### 2.5 NYS Geocoding Service

NYS Street & Address composite locator (ArcGIS geocoder):

* `https://gisservices.its.ny.gov/arcgis/rest/services/Locators/Street_and_Address_Composite/GeocodeServer/findAddressCandidates`

Used to transform a USPS-style address into `(x, y)` coordinates in a requested spatial reference (default: EPSG:3857).

---

## 3. API Design

We implement a single module `nysgis_api.py` with:

* A `NYSGISAPI` class encapsulating:

  * A shared `requests.Session`
  * Base URLs for LAS index layer, LAS file base, ortho tile base, WMS URL
* A `LidarTile` dataclass describing a LiDAR tile
* Methods for:

  * Geocoding addresses
  * Looking up LiDAR tiles by tile ID or by point
  * Building LiDAR + ortho download URLs
  * Building WMS `GetMap` URLs
  * High-level “address → assets” lookup

### 3.1 Core dataclass

```python
from dataclasses import dataclass
from typing import Optional


@dataclass
class LidarTile:
    tile_id: str
    filename: str
    direct_url: str
    ftp_path: Optional[str] = None
    collection: Optional[str] = None
    size_gb: Optional[float] = None
```

### 3.2 Key workflows

**1) Tile ID → URLs**

* `get_lidar_download_url(tile_id)` → `https://gisdata.ny.gov/.../tile_id.las` (or `DIRECT_DL`)
* `get_ortho_zip_url(tile_id)` → `https://gisdata.ny.gov/ortho/.../tile_id.zip`

**2) Address → Tile + URLs**

* `geocode_address(address)` → `(x, y)` in EPSG:3857
* `get_lidar_tile_by_point(x, y)` → `LidarTile` (e.g. `992175.las`)
* `get_ortho_zip_url(tile_id)` → `992175.zip`
* High-level wrapper: `get_assets_for_address(address)` → `(LidarTile, ortho_zip_url)`

---

## 4. Implementation: `src/nysgis_api.py`

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlencode
import json

import requests


# --- ArcGIS REST endpoints ---

# LAS tile index MapServer (vector indexes for LAS)
# Here we also use the FeatureServer variant for spatial queries.
LAS_INDEX_LAYER_URL = (
    "https://orthos.its.ny.gov/arcgis/rest/services/vector/las_indexes/MapServer/9"
)

# LAS index FeatureServer for NYC Topobathy 2017 (polygon index)
# Layer 10 in LAS_Indexes FeatureServer is "NYC - Topobathymetric 2017".
LAS_FEATURE_LAYER_URL = (
    "https://elevation.its.ny.gov/arcgis/rest/services/"
    "LAS_Indexes/FeatureServer/10"
)

# 2024 ortho WMS MapServer
ORTHO_WMS_URL = (
    "https://orthos.its.ny.gov/arcgis/rest/services/wms/2024/MapServer/WMSServer"
)

# --- Direct file bases for NYC 2017 LiDAR + NYC 2024 orthos ---

# NYC Topobathymetric 2017 LAS tiles
LIDAR_FILE_BASE = (
    "https://gisdata.ny.gov/elevation/LIDAR/NYC_TopoBathymetric2017"
)

# NYC 2024 ortho tiles (ZIPs of GeoTIFF tiles)
ORTHO_TILE_BASE = (
    "https://gisdata.ny.gov/ortho/nysdop12/new_york_city/spcs/tiles"
)

# --- NYS Geocoder ---

GEOCODER_FIND_URL = (
    "https://gisservices.its.ny.gov/arcgis/rest/services/"
    "Locators/Street_and_Address_Composite/GeocodeServer/findAddressCandidates"
)


@dataclass
class LidarTile:
    tile_id: str
    filename: str
    direct_url: str
    ftp_path: Optional[str] = None
    collection: Optional[str] = None
    size_gb: Optional[float] = None


class NYSGISAPI:
    """Minimal helper for NYS LiDAR + 2024 ortho.

    Key features:
      - Geocode addresses to coordinates (via Street_and_Address_Composite).
      - Query LAS tile index to get DIRECT_DL for a given tile_id.
      - Find the intersecting LAS tile given a point (x, y).
      - Build download URLs for LAS and ortho tiles.
      - Build WMS GetMap URLs for the 2024 ortho MapServer.
    """

    def __init__(
        self,
        las_index_layer_url: str = LAS_INDEX_LAYER_URL,
        las_feature_layer_url: str = LAS_FEATURE_LAYER_URL,
        lidar_file_base: str = LIDAR_FILE_BASE,
        ortho_tile_base: str = ORTHO_TILE_BASE,
        ortho_wms_url: str = ORTHO_WMS_URL,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.las_index_layer_url = las_index_layer_url.rstrip("/")
        self.las_feature_layer_url = las_feature_layer_url.rstrip("/")
        self.lidar_file_base = lidar_file_base.rstrip("/")
        self.ortho_tile_base = ortho_tile_base.rstrip("/")
        self.ortho_wms_url = ortho_wms_url
        self.session = session or requests.Session()

    # -------------------------
    # Geocoding helper
    # -------------------------

    def geocode_address(
        self,
        address: str,
        wkid: int = 3857,
        min_score: float = 80.0,
    ) -> Tuple[float, float]:
        """Geocode a postal address using the NYS Street_and_Address_Composite geocoder.

        Returns (x, y) in the requested spatial reference (default 3857 to match LAS_Indexes).
        Raises ValueError if no or low-confidence candidates are found.
        """
        params = {
            "SingleLine": address,
            "maxLocations": 1,
            "outSR": wkid,
            "f": "json",
        }
        resp = self.session.get(GEOCODER_FIND_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError(f"No geocoding candidates found for address={address!r}")

        best = candidates[0]
        score = best.get("score", 0)
        if score < min_score:
            raise ValueError(
                f"Low geocode score ({score}) for address={address!r}: "
                f"{best.get('address')}"
            )

        loc = best["location"]
        return float(loc["x"]), float(loc["y"])

    # -------------------------
    # LiDAR helpers (by tile ID)
    # -------------------------

    def get_lidar_tile(self, tile_id: str) -> LidarTile:
        """Look up a LiDAR tile by tile_id (e.g. '992175') using the LAS index MapServer.

        Uses the las_indexes MapServer, which exposes attributes like:
          FILENAME, FTP_PATH, COLLECTION, DIRECT_DL, LAS_GB.
        """
        filename = f"{tile_id}.las"

        params = {
            "f": "json",
            "where": f"FILENAME='{filename}'",
            "outFields": "*",
            "returnGeometry": "false",
        }

        url = f"{self.las_index_layer_url}/query"
        resp = self.session.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        features = data.get("features", [])
        if not features:
            raise ValueError(
                f"No LiDAR feature found for tile_id={tile_id!r} "
                f"(FILENAME={filename!r})."
            )

        attrs = features[0]["attributes"]

        direct_url = attrs.get("DIRECT_DL")
        # Fallback pattern if DIRECT_DL is missing
        if not direct_url:
            direct_url = f"{self.lidar_file_base}/{filename}"

        return LidarTile(
            tile_id=tile_id,
            filename=attrs.get("FILENAME", filename),
            direct_url=direct_url,
            ftp_path=attrs.get("FTP_PATH"),
            collection=attrs.get("COLLECTION"),
            size_gb=attrs.get("LAS_GB"),
        )

    def get_lidar_download_url(self, tile_id: str) -> str:
        """Convenience wrapper to return the direct LAS download URL
        for a given tile_id.
        """
        tile = self.get_lidar_tile(tile_id)
        return tile.direct_url

    # -------------------------
    # LiDAR helpers (by point)
    # -------------------------

    def get_lidar_tile_by_point(
        self,
        x: float,
        y: float,
        wkid: int = 3857,
    ) -> LidarTile:
        """Given a coordinate (x, y) in wkid, find the intersecting LiDAR tile
        in the NYC - Topobathymetric 2017 LAS index (FeatureServer/10).
        """
        geometry = {
            "x": x,
            "y": y,
            "spatialReference": {"wkid": wkid},
        }

        params = {
            "f": "json",
            "geometry": json.dumps(geometry),
            "geometryType": "esriGeometryPoint",
            "inSR": wkid,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "returnGeometry": "false",
        }

        url = f"{self.las_feature_layer_url}/query"
        resp = self.session.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        features = data.get("features", [])
        if not features:
            raise ValueError(
                f"No LAS tile found at point ({x}, {y}) "
                f"in layer {self.las_feature_layer_url}"
            )

        attrs = features[0]["attributes"]
        filename = attrs.get("FILENAME")
        if not filename:
            raise ValueError("LAS index feature missing FILENAME attribute.")

        direct_url = attrs.get("DIRECT_DL") or f"{self.lidar_file_base}/{filename}"

        return LidarTile(
            tile_id=filename.rsplit(".", 1)[0],
            filename=filename,
            direct_url=direct_url,
            ftp_path=attrs.get("FTP_PATH"),
            collection=attrs.get("COLLECTION"),
            size_gb=attrs.get("LAS_GB"),
        )

    # -------------------------
    # Ortho helpers (file-based)
    # -------------------------

    def get_ortho_zip_url(self, tile_id: str) -> str:
        """Build the ZIP URL for an ortho tile given a tile_id like '992175'.

        Example:
          992175 -> https://gisdata.ny.gov/ortho/nysdop12/new_york_city/spcs/tiles/992175.zip
        """
        return f"{self.ortho_tile_base}/{tile_id}.zip"

    # -------------------------
    # Ortho helpers (WMS)
    # -------------------------

    def build_ortho_wms_getmap_url(
        self,
        bbox: Tuple[float, float, float, float],
        width: int = 1024,
        height: int = 1024,
        crs: str = "EPSG:3857",
        img_format: str = "image/png",
        transparent: bool = True,
        layer_id: int = 0,
    ) -> str:
        """Construct a WMS GetMap URL for the 2024 ortho service.

        - bbox: (minx, miny, maxx, maxy) in the specified CRS.
        - layer_id: WMS layer index (0 by default; adapt per layer structure).
        """
        bbox_str = ",".join(map(str, bbox))

        params = {
            "service": "WMS",
            "request": "GetMap",
            "version": "1.3.0",
            "layers": str(layer_id),
            "styles": "",
            "crs": crs,
            "bbox": bbox_str,
            "width": str(width),
            "height": str(height),
            "format": img_format,
            "transparent": "TRUE" if transparent else "FALSE",
        }

        return f"{self.ortho_wms_url}?{urlencode(params)}"

    # -------------------------
    # Address → LAS + Ortho assets
    # -------------------------

    def get_assets_for_address(self, address: str):
        """Given a street address, return:
          - LidarTile (with direct_url)
          - ortho_zip_url for the matching tile_id

        Assumes the LAS FILENAME and ortho tile share the same numeric ID,
        e.g. 992175.las ↔ 992175.zip.
        """
        # 1) Geocode address → x, y in 3857
        x, y = self.geocode_address(address, wkid=3857)

        # 2) Find intersecting LAS tile polygon
        lidar_tile = self.get_lidar_tile_by_point(x, y, wkid=3857)

        # 3) Derive ortho tile ID from LAS filename
        tile_id = lidar_tile.filename.rsplit(".", 1)[0]
        ortho_zip_url = self.get_ortho_zip_url(tile_id)

        return lidar_tile, ortho_zip_url
```

---

## 5. Optional Integration with `config.py`

You can make `config.py` auto-derive dataset URLs from a single **tile ID** or **address**.

### 5.1 Config based on tile ID

Example (not enabled by default in this repo, but provided as a pattern):

```python
# config.py

import os
from nysgis_api import NYSGISAPI

# Base dirs
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Choose a canonical tile for your sample
TILE_ID = "992175"

_api = NYSGISAPI()

DATASETS = {
    "lidar": _api.get_lidar_download_url(TILE_ID),
    "satellite": _api.get_ortho_zip_url(TILE_ID),
}

FILENAMES = {
    # If you download .las directly:
    "lidar": os.path.join(DATA_DIR, "sample_lidar.las"),
    # ZIP of one or more GeoTIFF tiles (you unzip to a .tif later)
    "satellite": os.path.join(DATA_DIR, "sample_satellite.zip"),
}

OUTPUT_MESH = os.path.join(BASE_DIR, "output_mesh.ply")
```

For production use, you may want to:

* Cache resolved URLs to avoid repeated network calls on import.
* Use environment variables or a small setup script to pick the tile or address.

---

## 6. Example Usage Script

You can test the API from the project root with a simple script like:

```python
# scripts/example_nysgis_usage.py

from src.nysgis_api import NYSGISAPI


def main():
    api = NYSGISAPI()

    address = "123 Main St, Brooklyn, NY 11201"  # sample address

    lidar_tile, ortho_zip_url = api.get_assets_for_address(address)

    print("--- Assets for address ---")
    print("Address:", address)
    print("Tile ID:", lidar_tile.tile_id)
    print("LiDAR filename:", lidar_tile.filename)
    print("LiDAR URL:", lidar_tile.direct_url)
    print("Ortho ZIP:", ortho_zip_url)


if __name__ == "__main__":
    main()
```

Run it with:

```bash
python scripts/example_nysgis_usage.py
```

This will perform a live geocode + LAS index lookup and print the inferred tile + URLs.
