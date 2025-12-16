from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlencode
import json

import requests


# --- ArcGIS REST endpoints ---

# LAS tile index MapServer (vector indexes for LAS)
# Layer 9 is NYC TopoBathymetric 2017 - use MapServer (more reliable than FeatureServer)
LAS_INDEX_LAYER_URL = (
    "https://orthos.its.ny.gov/arcgis/rest/services/vector/las_indexes/MapServer/9"
)

# Use the same MapServer endpoint for queries (not FeatureServer - better coverage)
LAS_FEATURE_LAYER_URL = LAS_INDEX_LAYER_URL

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
    # Adjacent tile helpers
    # -------------------------

    def get_adjacent_tiles(
        self,
        tile_id: str,
        directions: Optional[list] = None,
    ) -> dict:
        """Get adjacent tile IDs based on NYS tile naming convention.
        
        NYS tiles use 6-digit IDs where first 3 digits are easting and last 3 are northing.
        Each tile is 5000ft x 5000ft. Adjacent tiles differ by 5 in the ID.
        
        Returns dict mapping direction -> tile_id (or None if invalid).
        """
        if directions is None:
            directions = ["N", "S", "E", "W", "NE", "NW", "SE", "SW"]
        
        try:
            tid = int(tile_id)
            easting = tid // 1000  # First 3 digits
            northing = tid % 1000  # Last 3 digits
        except ValueError:
            return {d: None for d in directions}
        
        # Each tile is 5000ft, IDs increment by 5 per tile
        offsets = {
            "N": (0, 5),
            "S": (0, -5),
            "E": (5, 0),
            "W": (-5, 0),
            "NE": (5, 5),
            "NW": (-5, 5),
            "SE": (5, -5),
            "SW": (-5, -5),
        }
        
        result = {}
        for d in directions:
            if d not in offsets:
                result[d] = None
                continue
            de, dn = offsets[d]
            new_e = easting + de
            new_n = northing + dn
            if new_e > 0 and new_n > 0 and new_e < 1000 and new_n < 1000:
                result[d] = f"{new_e:03d}{new_n:03d}"
            else:
                result[d] = None
        
        return result

    def check_tile_exists(self, tile_id: str) -> bool:
        """Check if a tile exists in the LAS index."""
        try:
            self.get_lidar_tile(tile_id)
            return True
        except (ValueError, Exception):
            return False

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
        # 1) Geocode address → x, y in 3857 (with retry without ZIP/city)
        try_addresses = [address]
        # If address has a ZIP, also try without the ZIP to improve geocoder hit rate
        parts = address.split(",")
        if parts and any(ch.isdigit() for ch in parts[-1]):
            try_addresses.append(",".join(parts[:-1]).strip())
        # Ensure city/state fallback
        if "NY" not in address:
            try_addresses.append(f"{address}, NY")

        last_err = None
        x = y = None
        for candidate in try_addresses:
            if not candidate:
                continue
            try:
                x, y = self.geocode_address(candidate, wkid=3857)
                address = candidate
                break
            except Exception as e:
                last_err = e
                continue
        if x is None or y is None:
            raise last_err or ValueError(f"Geocoding failed for address={address!r}")

        # 2) Find intersecting LAS tile polygon
        lidar_tile = self.get_lidar_tile_by_point(x, y, wkid=3857)

        # 3) Derive ortho tile ID from LAS filename
        tile_id = lidar_tile.filename.rsplit(".", 1)[0]
        ortho_zip_url = self.get_ortho_zip_url(tile_id)

        return lidar_tile, ortho_zip_url
