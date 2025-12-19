#!/usr/bin/env python3

"""Streamlit dashboard for Urban3D-DeepRecon building extraction.

Workflow:
1. Enter a NYC address
2. Fetch matching NYS LiDAR + 2024 orthophoto tiles
3. Load NYS building footprints baseline (county GDBs)
4. Optionally run SAM2/U-Net segmentation for comparison
5. Export building footprints as GeoJSON

Run:  streamlit run dashboard.py
"""

import os
import zipfile
import gzip
import shutil
from typing import Tuple, Optional

import numpy as np
import rasterio
from PIL import Image
import streamlit as st
import hashlib
import pandas as pd
import plotly.graph_objects as go
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy.ndimage import zoom as scipy_zoom
import json
import struct
import io
import torch

from shapely.geometry import box
from pyproj import Transformer
import geopandas as gpd
import pyogrio

from src.nysgis_api import NYSGISAPI
from src.segmentation import (
    smp_inference_segmentation,
    sam2_inference_segmentation,
    unet_patch_inference_segmentation,
)
from src.jp2_to_tif import convert_jp2_to_tif
from src.postprocess import postprocess_mask, las_to_dsm, robust_height_mask
from src.reconstruction import run_reconstruction


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PRECOMPUTED_ADDR_PATH = os.path.join(DATA_DIR, "precomputed_addresses.json")

GCS_BUCKET = os.environ.get("GCS_BUCKET", "citylens-001_site")
GCS_PREFIX = os.environ.get("GCS_PREFIX", "citylens/cache")
GCS_PROJECT = os.environ.get("GCS_PROJECT", None)  # Optional; Cloud Run infers from metadata

_gcs_client = None


def _get_processing_log() -> list[str]:
    st.session_state.setdefault("processing_log", [])
    return st.session_state["processing_log"]


def log_step(msg: str) -> None:
    if not msg:
        return
    _get_processing_log().append(str(msg))


def clear_processing_log() -> None:
    st.session_state["processing_log"] = []


def _get_gcs_client():
    """Lazy init GCS client; returns False if unavailable."""
    global _gcs_client
    if _gcs_client is None:
        try:
            from google.cloud import storage  # type: ignore

            # On Cloud Run, project is inferred from metadata server.
            # If GCS_PROJECT is set, use it explicitly.
            if GCS_PROJECT:
                _gcs_client = storage.Client(project=GCS_PROJECT)
            else:
                _gcs_client = storage.Client()
            print(f"[GCS] Client initialized: project={_gcs_client.project}, bucket={GCS_BUCKET}")
        except Exception as e:
            print(f"[GCS] Client init failed: {e}")
            _gcs_client = False
    return _gcs_client


@st.cache_data(show_spinner=False)
def _load_precomputed_addresses() -> dict[str, list[dict[str, str]]]:
    """Load featured/precomputed addresses from JSON if present."""
    try:
        if not os.path.exists(PRECOMPUTED_ADDR_PATH):
            return {}
        with open(PRECOMPUTED_ADDR_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        out: dict[str, list[dict[str, str]]] = {}
        if isinstance(data, dict):
            for k, v in data.items():
                if not isinstance(v, list):
                    continue
                entries: list[dict[str, str]] = []
                for item in v:
                    addr = None
                    label = None
                    if isinstance(item, dict):
                        addr = item.get("address")
                        label = item.get("label")
                    elif isinstance(item, str):
                        addr = item
                    if isinstance(addr, str) and addr.strip():
                        entry: dict[str, str] = {"address": addr.strip()}
                        if isinstance(label, str) and label.strip():
                            entry["label"] = label.strip()
                        entries.append(entry)
                if entries:
                    out[str(k)] = entries
        return out
    except Exception:
        return {}


def _gcs_blob(filename: str):
    if not GCS_BUCKET:
        print(f"[GCS] No bucket configured")
        return None
    client = _get_gcs_client()
    if not client:
        print(f"[GCS] No client available")
        return None
    try:
        bucket = client.bucket(GCS_BUCKET)
        return bucket.blob(f"{GCS_PREFIX.rstrip('/')}/{filename}")
    except Exception as e:
        print(f"[GCS] Blob creation failed: {e}")
        return None


NYC_COUNTY_FOOTPRINT_ZIPS: dict[str, str] = {
    "Bronx": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Bronx_Building_Footprints.zip",
    "Kings": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Kings_Building_Footprints.zip",
    "New York": "https://gisdata.ny.gov/GISData/State/Building_Footprints/New_York_Building_Footprints.zip",
    "Queens": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Queens_Building_Footprints.zip",
    "Richmond": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Richmond_Building_Footprints.zip",
}


def _safe_filename_from_url(url: str) -> str:
    # Keep it simple: last path segment, with spaces preserved.
    return url.split("/")[-1]


def _find_first_gdb_dir(root: str) -> Optional[str]:
    """Find first *.gdb directory under root."""
    if not os.path.exists(root):
        return None
    for dirpath, dirnames, _filenames in os.walk(root):
        for dn in dirnames:
            if dn.lower().endswith(".gdb"):
                return os.path.join(dirpath, dn)
    return None


def _ensure_county_footprints_gdb(*, county: str) -> str:
    """Ensure a county building footprints GDB is present locally.

    Returns the path to the extracted *.gdb directory.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Prefer any pre-existing structure (user may have already extracted it).
    preferred = os.path.join(DATA_DIR, f"{county}_Building_Footprints", f"{county}_Building_Footprints.gdb")
    if os.path.exists(preferred):
        return preferred

    # Some datasets may be extracted into a flat folder already.
    alt_root = os.path.join(DATA_DIR, f"{county}_Building_Footprints")
    alt_gdb = _find_first_gdb_dir(alt_root)
    if alt_gdb:
        return alt_gdb

    # Download and extract.
    url = NYC_COUNTY_FOOTPRINT_ZIPS[county]
    # URL contains spaces for "New York"; requests handles it, but normalize for cache key and filesystem.
    dest_dir = os.path.join(DATA_DIR, f"{county}_Building_Footprints")
    os.makedirs(dest_dir, exist_ok=True)
    zip_name = _safe_filename_from_url(url)
    zip_path = os.path.join(dest_dir, zip_name)

    if not os.path.exists(zip_path):
        # Quote spaces defensively (works with requests too).
        safe_url = url.replace(" ", "%20")
        download_file(safe_url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    gdb_path = _find_first_gdb_dir(dest_dir)
    if not gdb_path:
        raise RuntimeError(f"Could not find .gdb after extracting: {zip_path}")
    return gdb_path


def _ensure_nyc_footprints_gdbs() -> dict[str, str]:
    """Ensure all NYC county GDBs exist and return county->gdb_path."""
    out: dict[str, str] = {}
    for county in ["Bronx", "Kings", "New York", "Queens", "Richmond"]:
        out[county] = _ensure_county_footprints_gdb(county=county)
    return out


def _discover_local_nyc_footprints_gdbs() -> dict[str, str]:
    """Discover already-downloaded NYC county GDBs without downloading anything."""
    out: dict[str, str] = {}
    for county in ["Bronx", "Kings", "New York", "Queens", "Richmond"]:
        preferred = os.path.join(DATA_DIR, f"{county}_Building_Footprints", f"{county}_Building_Footprints.gdb")
        if os.path.exists(preferred):
            out[county] = preferred
            continue
        alt_root = os.path.join(DATA_DIR, f"{county}_Building_Footprints")
        alt_gdb = _find_first_gdb_dir(alt_root)
        if alt_gdb:
            out[county] = alt_gdb
    return out


def _layer_name_from_gdb(gdb_path: str) -> str:
    layers = pyogrio.list_layers(gdb_path)
    # list_layers returns a (n,2) array-like: [name, geom_type]
    if hasattr(layers, "shape") and layers.shape[0] >= 1:
        return str(layers[0][0])
    # Fallback
    return os.path.splitext(os.path.basename(gdb_path))[0]
@st.cache_data(show_spinner=False)
def _load_nys_baseline_footprints_for_tile(
    *,
    ortho_tif_path: str,
    gdb_paths: tuple[str, ...],
    gdb_mtimes: tuple[float, ...],
) -> dict:
    """Load NYS building footprints for the tile bounds and rasterize to the ortho grid.

    Returns:
        {"mask": bool ndarray (H,W), "gdf": GeoDataFrame (in ortho CRS)}
    """
    if not os.path.exists(ortho_tif_path):
        raise FileNotFoundError(ortho_tif_path)

    with rasterio.open(ortho_tif_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        crs = src.crs
        b = src.bounds

    tile_bounds_geom = box(float(b.left), float(b.bottom), float(b.right), float(b.top))

    all_parts: list[gpd.GeoDataFrame] = []
    for gdb_path in gdb_paths:
        if not os.path.exists(gdb_path):
            continue

        layer = _layer_name_from_gdb(gdb_path)
        info = pyogrio.read_info(gdb_path, layer=layer)
        src_crs = info.get("crs")
        if not src_crs:
            continue

        # Transform tile bounds into the GDB CRS for bbox filtering.
        try:
            if str(src_crs) == str(crs):
                minx, miny, maxx, maxy = float(b.left), float(b.bottom), float(b.right), float(b.top)
            else:
                tf = Transformer.from_crs(crs, src_crs, always_xy=True)
                xs = [float(b.left), float(b.right), float(b.left), float(b.right)]
                ys = [float(b.bottom), float(b.bottom), float(b.top), float(b.top)]
                tx, ty = tf.transform(xs, ys)
                minx, maxx = float(min(tx)), float(max(tx))
                miny, maxy = float(min(ty)), float(max(ty))
        except Exception:
            continue

        try:
            gdf = pyogrio.read_dataframe(
                gdb_path,
                layer=layer,
                bbox=(minx, miny, maxx, maxy),
                columns=["NYSGeo_Source", "Source", "SourceDate"],
            )
        except Exception:
            # Some GDAL builds reject columns= for OpenFileGDB; fall back to geometry-only.
            try:
                gdf = pyogrio.read_dataframe(gdb_path, layer=layer, bbox=(minx, miny, maxx, maxy))
            except Exception:
                continue

        if gdf is None or len(gdf) == 0:
            continue

        # Ensure CRS and reproject to ortho CRS
        if gdf.crs is None:
            gdf = gdf.set_crs(src_crs)
        if str(gdf.crs) != str(crs):
            try:
                gdf = gdf.to_crs(crs)
            except Exception:
                continue

        # Clip to tile bounds
        try:
            gdf = gdf[gdf.geometry.notnull()].copy()
            if len(gdf) == 0:
                continue
            gdf = gdf[gdf.geometry.intersects(tile_bounds_geom)].copy()
        except Exception:
            pass

        if len(gdf) == 0:
            continue
        all_parts.append(gdf)

    if not all_parts:
        return {"mask": np.zeros((h, w), dtype=bool), "gdf": gpd.GeoDataFrame(geometry=[], crs=crs)}

    gdf_all = pd.concat(all_parts, ignore_index=True)
    gdf_all = gpd.GeoDataFrame(gdf_all, geometry="geometry", crs=crs)

    # Rasterize to ortho grid
    from rasterio.features import rasterize

    shapes = [(geom, 1) for geom in gdf_all.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        mask = np.zeros((h, w), dtype=bool)
    else:
        mask_u8 = rasterize(
            shapes=shapes,
            out_shape=(h, w),
            transform=transform,
            fill=0,
            default_value=1,
            all_touched=False,
            dtype="uint8",
        )
        mask = (mask_u8 > 0)

    return {"mask": mask, "gdf": gdf_all}


def _las_file_seems_valid(las_path: str) -> bool:
    """Best-effort validation to catch truncated/corrupt LAS downloads."""
    try:
        import laspy

        if not os.path.exists(las_path):
            return False
        file_size = os.path.getsize(las_path)
        if file_size < 256:
            return False

        with laspy.open(las_path) as reader:
            header = reader.header
            offset = int(getattr(header, "offset_to_point_data", 0) or 0)
            if offset <= 0 or file_size < offset:
                return False
            point_len = None
            pf = getattr(header, "point_format", None)
            if pf is not None and hasattr(pf, "size"):
                point_len = int(pf.size)
            if not point_len:
                point_len = int(getattr(header, "point_data_record_length", 0) or 0)
            if point_len <= 0:
                return False
            data_bytes = file_size - offset
            return (data_bytes % point_len) == 0
    except Exception:
        return False


@st.cache_data(show_spinner=False)
def _load_point_cloud_preview(
    lidar_path: str,
    max_points: int,
    seed: int = 0,
    lidar_mtime: Optional[float] = None,
) -> Optional[pd.DataFrame]:
    """Load and subsample LiDAR points for fast in-app visualization.

    Returns a DataFrame with columns x,y,z,r,g,b in a local (meter) coordinate
    frame (centered around the tile). This avoids lat/lon map assumptions.
    """
    try:
        import laspy

        # If a cached/partial file exists, laspy can throw "buffer size must be a multiple...".
        # Return None here; download validation/redownload happens earlier in the pipeline.
        las = laspy.read(lidar_path)
        x = np.asarray(las.x)
        y = np.asarray(las.y)
        z = np.asarray(las.z)

        mask = robust_height_mask(z)
        if not np.any(mask):
            return None

        x, y, z = x[mask], y[mask], z[mask]
        n = x.shape[0]
        if n == 0:
            return None

        max_points = int(max(1, max_points))
        if n > max_points:
            rng = np.random.default_rng(int(seed))
            idx = rng.choice(n, size=max_points, replace=False)
            x = x[idx]
            y = y[idx]
            z = z[idx]

        # Center points to keep coordinates stable for browser rendering
        x0 = float(np.median(x))
        y0 = float(np.median(y))
        z0 = float(np.median(z))
        x = (x - x0).astype(np.float32)
        y = (y - y0).astype(np.float32)
        z = (z - z0).astype(np.float32)

        # Color by height (blue->red) for quick structure readability
        z_min = float(np.nanmin(z))
        z_max = float(np.nanmax(z))
        denom = (z_max - z_min) if (z_max - z_min) > 1e-6 else 1.0
        t = np.clip((z - z_min) / denom, 0.0, 1.0)
        r = (255.0 * t).astype(np.uint8)
        g = (180.0 * (1.0 - np.abs(t - 0.5) * 2.0)).astype(np.uint8)
        b = (255.0 * (1.0 - t)).astype(np.uint8)

        return pd.DataFrame({"x": x, "y": y, "z": z, "r": r, "g": g, "b": b})
    except Exception as e:
        st.warning(f"Could not load LiDAR preview: {e}")
        return None


@st.cache_data(show_spinner=False)
def _build_textured_terrain_preview(
    *,
    ortho_tif_path: str,
    lidar_path: str,
    target_grid: int = 256,
    z_exaggeration: float = 1.0,
    ortho_mtime: Optional[float] = None,
    lidar_mtime: Optional[float] = None,
) -> Optional[dict]:
    """Build a lightweight textured terrain mesh from LiDAR DSM + orthophoto.

    Uses a downsampled grid to keep Plotly interactive and maps orthophoto RGB to
    per-vertex colors (approximate texture). Returns Plotly Mesh3d inputs.
    """
    if not (os.path.exists(ortho_tif_path) and os.path.exists(lidar_path)):
        return None

    with rasterio.open(ortho_tif_path) as src:
        h0, w0 = src.height, src.width
        transform0 = src.transform
        # Choose integer downsample factor to keep grid manageable
        target_grid = int(max(32, target_grid))
        scale = float(max(h0, w0)) / float(target_grid)
        scale = max(scale, 1.0)
        h = int(np.ceil(float(h0) / scale))
        w = int(np.ceil(float(w0) / scale))

        # Exact scale factors (important when ceil() makes h,w not match integer scale)
        x_scale = float(w0) / float(w)
        y_scale = float(h0) / float(h)

        # Read ortho downsampled to match grid.
        # Some orthos are RGB (3), RGBA (4), or grayscale (1).
        if src.count >= 3:
            bands = src.read(
                indexes=[1, 2, 3],
                out_shape=(3, h, w),
                resampling=Resampling.bilinear,
            )
            rgb = np.transpose(bands, (1, 2, 0))
        elif src.count == 1:
            band = src.read(
                1,
                out_shape=(h, w),
                resampling=Resampling.bilinear,
            )
            rgb = np.repeat(band[:, :, None], 3, axis=2)
        else:
            raise ValueError(f"Unsupported ortho band count: {src.count}")

        if rgb.dtype != np.uint8:
            rgb = rgb.astype(np.float32)
            rgb -= rgb.min()
            if rgb.max() > 0:
                rgb /= rgb.max()
            rgb = (rgb * 255).astype(np.uint8)

        # Rasterize DSM at the same downsampled grid
        transform = transform0 * Affine.scale(x_scale, y_scale)
        dsm = las_to_dsm(lidar_path, (h, w), transform)

    if dsm is None:
        return None

    dsm = dsm.astype(np.float32)
    fill = float(np.nanmedian(dsm)) if np.isfinite(np.nanmedian(dsm)) else 0.0
    dsm = np.where(np.isnan(dsm), fill, dsm)
    base = float(np.min(dsm))
    z = (dsm - base) * float(z_exaggeration)

    # Local XY in meters (centered)
    pixel_m = float(abs(transform.a))
    xs = (np.arange(w, dtype=np.float32) - (w - 1) / 2.0) * pixel_m
    ys = (np.arange(h, dtype=np.float32) - (h - 1) / 2.0) * pixel_m
    xx, yy = np.meshgrid(xs, ys)

    # Flatten vertices
    x = xx.ravel()
    y = (-yy).ravel()  # flip so it feels more natural in 3D view
    zf = z.ravel()

    # Faces for a grid (two triangles per cell)
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, :-1].ravel()
    d = idx[1:, 1:].ravel()

    i = np.concatenate([a, b])
    j = np.concatenate([b, d])
    k = np.concatenate([c, c])

    # Per-vertex colors from RGB
    flat_rgb = rgb.reshape(-1, 3)
    vertexcolor = [f"rgb({int(r)},{int(g)},{int(bv)})" for r, g, bv in flat_rgb]

    return {
        "x": x,
        "y": y,
        "z": zf,
        "i": i,
        "j": j,
        "k": k,
        "vertexcolor": vertexcolor,
        "flat_rgb": flat_rgb,  # keep raw RGB for GLB export
        "grid_shape": (h, w),
        "scale": scale,
        "pixel_m": pixel_m,
        "z_raw": z,  # keep 2D grid for overlay blending
        "dsm_base": base,
    }


def _export_terrain_glb(terrain_mesh: dict) -> bytes:
    """Export the terrain mesh to GLB (binary glTF) format for external viewers."""
    x = np.asarray(terrain_mesh["x"], dtype=np.float32)
    y = np.asarray(terrain_mesh["y"], dtype=np.float32)
    z = np.asarray(terrain_mesh["z"], dtype=np.float32)
    positions = np.column_stack([x, z, -y]).astype(np.float32)  # glTF is Y-up
    
    i = np.asarray(terrain_mesh["i"], dtype=np.uint32)
    j = np.asarray(terrain_mesh["j"], dtype=np.uint32)
    k = np.asarray(terrain_mesh["k"], dtype=np.uint32)
    indices = np.column_stack([i, j, k]).ravel().astype(np.uint32)
    
    # Handle both new format (flat_rgb) and old cached format (vertexcolor strings)
    if "flat_rgb" in terrain_mesh:
        colors = terrain_mesh["flat_rgb"].astype(np.uint8)
    else:
        # Reconstruct from vertexcolor strings like "rgb(R,G,B)"
        import re
        rgb_pattern = re.compile(r"rgb\((\d+),(\d+),(\d+)\)")
        colors = []
        for vc in terrain_mesh["vertexcolor"]:
            m = rgb_pattern.match(vc)
            if m:
                colors.append([int(m.group(1)), int(m.group(2)), int(m.group(3))])
            else:
                colors.append([128, 128, 128])
        colors = np.array(colors, dtype=np.uint8)
    # Add alpha channel
    colors_rgba = np.column_stack([colors, np.full(len(colors), 255, dtype=np.uint8)])
    
    # Build binary buffer
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    col_bytes = colors_rgba.tobytes()
    
    # Pad to 4-byte alignment
    def pad4(b: bytes) -> bytes:
        r = len(b) % 4
        return b + b'\x00' * (4 - r) if r else b
    
    pos_bytes = pad4(pos_bytes)
    idx_bytes = pad4(idx_bytes)
    col_bytes = pad4(col_bytes)
    
    buffer_data = pos_bytes + idx_bytes + col_bytes
    
    pos_min = positions.min(axis=0).tolist()
    pos_max = positions.max(axis=0).tolist()
    
    gltf = {
        "asset": {"version": "2.0", "generator": "Urban3D-DeepRecon"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "COLOR_0": 2},
                "indices": 1,
                "mode": 4,  # TRIANGULAR
            }]
        }],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(x), "type": "VEC3", "min": pos_min, "max": pos_max},
            {"bufferView": 1, "componentType": 5125, "count": len(indices), "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5121, "count": len(x), "type": "VEC4", "normalized": True},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes), "target": 34963},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(idx_bytes), "byteLength": len(col_bytes), "target": 34962},
        ],
        "buffers": [{"byteLength": len(buffer_data)}],
    }
    
    gltf_json = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    # Pad JSON to 4-byte alignment
    gltf_json = gltf_json + b' ' * ((4 - len(gltf_json) % 4) % 4)
    
    # GLB structure: header (12) + JSON chunk (8 + json) + BIN chunk (8 + bin)
    total_length = 12 + 8 + len(gltf_json) + 8 + len(buffer_data)
    
    glb = io.BytesIO()
    # Header
    glb.write(b'glTF')  # magic
    glb.write(struct.pack('<I', 2))  # version
    glb.write(struct.pack('<I', total_length))  # length
    # JSON chunk
    glb.write(struct.pack('<I', len(gltf_json)))  # chunk length
    glb.write(b'JSON')  # chunk type
    glb.write(gltf_json)
    # BIN chunk
    glb.write(struct.pack('<I', len(buffer_data)))  # chunk length
    glb.write(b'BIN\x00')  # chunk type
    glb.write(buffer_data)
    
    return glb.getvalue()


@st.cache_data(show_spinner=False)
def _fetch_osm_buildings(bbox_wgs84: tuple) -> Optional[list]:
    """Fetch building footprints from OpenStreetMap via Overpass API.
    
    bbox_wgs84: (min_lon, min_lat, max_lon, max_lat) in WGS84.
    Returns list of (name, polygon_coords) or None on failure.
    """
    import requests
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    overpass_url = "https://overpass-api.de/api/interpreter"
    query = f"""
    [out:json][timeout:25];
    (
      way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["building"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;
    """
    try:
        resp = requests.post(overpass_url, data={"data": query}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return None
    
    # Parse nodes and ways
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data.get("elements", []) if e["type"] == "node"}
    buildings = []
    for e in data.get("elements", []):
        if e["type"] == "way" and "nodes" in e:
            coords = [nodes.get(n) for n in e["nodes"] if n in nodes]
            if len(coords) >= 3:
                name = e.get("tags", {}).get("name", "")
                buildings.append((name, coords))
    return buildings if buildings else None


def _blend_segmentation_overlay(
    flat_rgb: np.ndarray,
    seg_mask: np.ndarray,
    grid_shape: tuple,
    alpha: float = 0.4,
    color: tuple = (255, 80, 80),
) -> list:
    """Blend segmentation mask onto terrain vertex colors."""
    h, w = grid_shape
    # Resize segmentation mask to terrain grid
    if seg_mask.shape != (h, w):
        from skimage.transform import resize
        seg_resized = resize(seg_mask.astype(np.float32), (h, w), order=0) > 0.5
    else:
        seg_resized = seg_mask
    
    seg_flat = seg_resized.ravel()
    blended = flat_rgb.copy().astype(np.float32)
    
    # Blend where mask is True
    mask_idx = np.where(seg_flat)[0]
    for ch in range(3):
        blended[mask_idx, ch] = (1 - alpha) * blended[mask_idx, ch] + alpha * color[ch]
    
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in blended]


def download_file(url: str, dest_path: str) -> None:
    """Download a URL to dest_path."""
    import requests

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    tmp_path = dest_path + ".part"
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        bytes_downloaded = 0
        chunk_size = 8192

        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                bytes_downloaded += len(chunk)

    # If server provided content-length, ensure we got all bytes.
    if total is not None and bytes_downloaded != total:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise RuntimeError(f"Download incomplete for {url} ({bytes_downloaded}/{total} bytes)")

    os.replace(tmp_path, dest_path)


def download_with_gcs_cache(url: str, dest_path: str) -> str:
    """Download file with optional GCS cache.

    Returns:
        "gcs" if satisfied from GCS cache, otherwise "origin".
    """
    is_las = dest_path.lower().endswith(".las")
    blob_name = os.path.basename(dest_path) + (".gz" if is_las else "")
    blob = _gcs_blob(blob_name)

    # Try cache (prefer compressed for LAS)
    if blob and blob.exists():
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = dest_path + ".download"
        try:
            blob.download_to_filename(tmp_path)
            if is_las and blob_name.endswith(".gz"):
                with gzip.open(tmp_path, "rb") as f_in, open(dest_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            else:
                os.replace(tmp_path, dest_path)
            return "gcs"
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            pass

    # Fallback to origin download
    download_file(url, dest_path)

    # Upload back to cache
    if blob:
        try:
            blob.cache_control = "public, max-age=604800"
            if is_las:
                gz_path = dest_path + ".gz"
                with open(dest_path, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=5) as f_out:
                    shutil.copyfileobj(f_in, f_out)
                blob.upload_from_filename(gz_path)
                os.remove(gz_path)
            else:
                blob.upload_from_filename(dest_path)
            # Keep uploads silent; details go to QA log.
            log_step(f"Cached to GCS: gs://{blob.bucket.name}/{blob.name}")
        except Exception:
            pass

    return "origin"


def upload_segmentation_to_gcs(
    local_seg_path: str,
    tile_id: str,
    method: str,
    key_hash: str,
    *,
    verbose: bool = False,
) -> bool:
    """Upload segmentation mask to GCS cache for future reuse.
    
    Returns True if successful, False otherwise.
    """
    if not local_seg_path or not os.path.exists(local_seg_path):
        return False
    
    blob_name = f"{tile_id}_{method}_{key_hash}_segmentation.png"
    blob = _gcs_blob(blob_name)
    
    if not blob:
        return False
    
    try:
        blob.cache_control = "public, max-age=2592000"  # 30 days
        blob.upload_from_filename(local_seg_path, content_type="image/png")
        if verbose:
            log_step(f"Segmentation uploaded to GCS: gs://{blob.bucket.name}/{blob.name}")
        return True
    except Exception as e:
        if verbose:
            log_step(f"Segmentation upload to GCS failed: {e}")
        return False


def download_segmentation_from_gcs(
    tile_id: str,
    method: str,
    key_hash: str,
    dest_path: str,
    *,
    verbose: bool = False,
) -> bool:
    """Download segmentation mask from GCS cache if available.
    
    Returns True if successful, False otherwise.
    """
    blob_name = f"{tile_id}_{method}_{key_hash}_segmentation.png"
    blob = _gcs_blob(blob_name)
    
    if not blob:
        print(f"[GCS] download_segmentation_from_gcs: blob is None for {blob_name}")
        return False
    
    try:
        exists = blob.exists()
        print(f"[GCS] Blob {blob_name} exists={exists}")
        if not exists:
            return False
    except Exception as e:
        print(f"[GCS] blob.exists() check failed: {e}")
        return False
    
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        blob.download_to_filename(dest_path)
        if verbose:
            log_step(f"Using GCS cache: gs://{blob.bucket.name}/{blob.name}")
        print(f"[GCS] Downloaded {blob_name} to {dest_path}")
        return True
    except Exception as e:
        print(f"[GCS] Download failed for {blob_name}: {e}")
        return False



def _ensure_valid_las(
    *,
    tile_id: str,
    lidar_path: str,
    api: Optional[NYSGISAPI] = None,
    max_redownloads: int = 1,
) -> None:
    """Validate LAS; if it looks truncated, delete and re-download."""
    api = api or NYSGISAPI()
    if _las_file_seems_valid(lidar_path):
        return

    # Retry by deleting and downloading again.
    for attempt in range(max_redownloads):
        try:
            if os.path.exists(lidar_path):
                os.remove(lidar_path)
        except OSError:
            pass

        tile = api.get_lidar_tile(tile_id)
        download_file(tile.direct_url, lidar_path)
        if _las_file_seems_valid(lidar_path):
            return

    raise RuntimeError(
        f"LiDAR file appears corrupted/truncated: {lidar_path}. "
        "Try deleting it and re-downloading (network interruptions can leave partial .las files)."
    )


def prepare_tile_for_address(address: str) -> Tuple[str, str, str]:
    """Resolve address -> tile, download LAS + ortho ZIP, and extract GeoTIFF.

    Returns:
        (tile_id, lidar_path, ortho_tif_path)
    """
    api = NYSGISAPI()

    log_step("Resolving address to NYS tile")
    lidar_tile, ortho_zip_url = api.get_assets_for_address(address)
    # Record successful address
    if address and isinstance(address, str):
        recent = st.session_state.get("recent_addresses", [])
        if address not in recent:
            recent = [address] + recent
            st.session_state["recent_addresses"] = recent[:8]
    tile_id = lidar_tile.tile_id
    log_step(f"Address resolved to NYS tile {tile_id}")

    # Prepare paths
    os.makedirs(DATA_DIR, exist_ok=True)
    lidar_path = os.path.join(DATA_DIR, f"{tile_id}.las")
    ortho_zip_path = os.path.join(DATA_DIR, f"{tile_id}.zip")

    # Download LAS
    if os.path.exists(lidar_path):
        log_step("LiDAR loaded (cached)")
    else:
        src = download_with_gcs_cache(lidar_tile.direct_url, lidar_path)
        log_step("LiDAR loaded (cached)" if src == "gcs" else "LiDAR downloaded")

    # Validate LAS (cached downloads can be partial/truncated)
    try:
        _ensure_valid_las(tile_id=tile_id, lidar_path=lidar_path, api=api)
    except Exception as e:
        log_step(f"LiDAR validation warning: {e}")

    # Download ortho ZIP
    if os.path.exists(ortho_zip_path):
        log_step("Orthophoto loaded (cached)")
    else:
        src = download_with_gcs_cache(ortho_zip_url, ortho_zip_path)
        log_step("Orthophoto loaded (cached)" if src == "gcs" else "Orthophoto downloaded")

    ortho_tif_path = os.path.join(DATA_DIR, f"{tile_id}.tif")
    if not os.path.exists(ortho_tif_path):
        with zipfile.ZipFile(ortho_zip_path, "r") as zf:
            members = zf.namelist()

            # Prefer TIF directly if present
            tif_members = [m for m in members if m.lower().endswith(".tif")]
            if tif_members:
                member = tif_members[0]
                extracted_path = zf.extract(member, DATA_DIR)
                # Normalize to our expected filename
                if extracted_path != ortho_tif_path:
                    os.replace(extracted_path, ortho_tif_path)
            else:
                # Fall back to JP2 + sidecars, then convert to GeoTIFF
                jp2_members = [m for m in members if m.lower().endswith(".jp2")]
                if not jp2_members:
                    raise RuntimeError("No .tif or .jp2 file found inside ortho ZIP")

                jp2_member = jp2_members[0]
                base_name = os.path.splitext(os.path.basename(jp2_member))[0]
                sidecar_exts = [".aux", ".j2w", ".tab"]
                sidecar_members = [
                    m
                    for m in members
                    for ext in sidecar_exts
                    if m.lower().endswith(ext) and base_name in os.path.basename(m)
                ]

                # Extract JP2 and relevant sidecars into DATA_DIR
                jp2_path = zf.extract(jp2_member, DATA_DIR)
                extracted_sidecars = []
                for m in sidecar_members:
                    extracted_sidecars.append(zf.extract(m, DATA_DIR))

                # Convert JP2 -> GeoTIFF using existing helper
                convert_jp2_to_tif(jp2_path, ortho_tif_path)

                # Clean up extracted intermediates to save space
                if os.environ.get("KEEP_TILE_ARCHIVES", "0") != "1":
                    for p in [jp2_path, *extracted_sidecars]:
                        try:
                            if p and os.path.exists(p):
                                os.remove(p)
                        except OSError:
                            pass

    # Optionally remove ortho ZIP after we have the GeoTIFF
    if os.environ.get("KEEP_TILE_ARCHIVES", "0") != "1":
        try:
            if os.path.exists(ortho_zip_path):
                os.remove(ortho_zip_path)
        except OSError:
            pass

    return tile_id, lidar_path, ortho_tif_path


def prepare_tile_for_tile_id(tile_id: str, api: Optional[NYSGISAPI] = None) -> Tuple[str, str]:
    """Download LAS + ortho ZIP for a given tile_id and return local paths.

    Returns:
        (lidar_path, ortho_tif_path)
    """
    api = api or NYSGISAPI()
    os.makedirs(DATA_DIR, exist_ok=True)

    lidar_path = os.path.join(DATA_DIR, f"{tile_id}.las")
    ortho_zip_path = os.path.join(DATA_DIR, f"{tile_id}.zip")
    ortho_tif_path = os.path.join(DATA_DIR, f"{tile_id}.tif")

    # LiDAR
    if not os.path.exists(lidar_path):
        tile = api.get_lidar_tile(tile_id)
        download_file(tile.direct_url, lidar_path)

    # Validate LAS (cached downloads can be partial/truncated)
    _ensure_valid_las(tile_id=tile_id, lidar_path=lidar_path, api=api)

    # Ortho ZIP
    if not os.path.exists(ortho_zip_path):
        ortho_zip_url = api.get_ortho_zip_url(tile_id)
        download_file(ortho_zip_url, ortho_zip_path)

    # Extract ortho GeoTIFF
    if not os.path.exists(ortho_tif_path):
        with zipfile.ZipFile(ortho_zip_path, "r") as zf:
            members = zf.namelist()
            tif_members = [m for m in members if m.lower().endswith(".tif")]
            if tif_members:
                member = tif_members[0]
                extracted_path = zf.extract(member, DATA_DIR)
                if extracted_path != ortho_tif_path:
                    os.replace(extracted_path, ortho_tif_path)
            else:
                jp2_members = [m for m in members if m.lower().endswith(".jp2")]
                if not jp2_members:
                    raise RuntimeError("No .tif or .jp2 file found inside ortho ZIP")
                jp2_member = jp2_members[0]
                base_name = os.path.splitext(os.path.basename(jp2_member))[0]
                sidecar_exts = [".aux", ".j2w", ".tab"]
                sidecar_members = [
                    m
                    for m in members
                    for ext in sidecar_exts
                    if m.lower().endswith(ext) and base_name in os.path.basename(m)
                ]
                jp2_path = zf.extract(jp2_member, DATA_DIR)
                extracted_sidecars = []
                for m in sidecar_members:
                    extracted_sidecars.append(zf.extract(m, DATA_DIR))
                convert_jp2_to_tif(jp2_path, ortho_tif_path)

                if os.environ.get("KEEP_TILE_ARCHIVES", "0") != "1":
                    for p in [jp2_path, *extracted_sidecars]:
                        try:
                            if p and os.path.exists(p):
                                os.remove(p)
                        except OSError:
                            pass

    if os.environ.get("KEEP_TILE_ARCHIVES", "0") != "1":
        try:
            if os.path.exists(ortho_zip_path):
                os.remove(ortho_zip_path)
        except OSError:
            pass

    return lidar_path, ortho_tif_path


def _grid_world_xy(transform: Affine, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pixel center coordinates for a raster grid in its CRS."""
    # Center-of-pixel coordinates
    cols = np.arange(w, dtype=np.float32) + 0.5
    rows = np.arange(h, dtype=np.float32) + 0.5
    cc, rr = np.meshgrid(cols, rows)
    xw = transform.c + cc * transform.a + rr * transform.b
    yw = transform.f + cc * transform.d + rr * transform.e
    return xw.astype(np.float32), yw.astype(np.float32)


def _build_textured_terrain_preview_world(
    *,
    ortho_tif_path: str,
    lidar_path: str,
    target_grid: int,
    z_exaggeration: float,
    origin_xy: Optional[tuple[float, float]] = None,
) -> Optional[dict]:
    """Like _build_textured_terrain_preview, but returns x/y in a shared CRS frame.

    If origin_xy is provided, x/y are shifted by that origin so the plot remains near zero.
    """
    mesh = _build_textured_terrain_preview(
        ortho_tif_path=ortho_tif_path,
        lidar_path=lidar_path,
        target_grid=target_grid,
        z_exaggeration=z_exaggeration,
        ortho_mtime=(os.path.getmtime(ortho_tif_path) if os.path.exists(ortho_tif_path) else None),
        lidar_mtime=(os.path.getmtime(lidar_path) if os.path.exists(lidar_path) else None),
    )
    if mesh is None:
        return None

    # Re-open ortho to match the downsample grid shape (h,w)
    # and compute world-aligned x/y that span the tile bounds.
    #
    # Important: If we use pixel-center coordinates, separate tiles will show visible
    # gaps at coarse grids because the mesh doesn't reach the dataset bounds.
    # Spanning bounds via linspace makes adjacent tiles touch cleanly.
    with rasterio.open(ortho_tif_path) as src:
        h0, w0 = src.height, src.width
        transform0 = src.transform
        bounds = src.bounds
        target_grid = int(max(32, int(target_grid)))
        scale = float(max(h0, w0)) / float(target_grid)
        scale = max(scale, 1.0)
        h = int(np.ceil(float(h0) / scale))
        w = int(np.ceil(float(w0) / scale))

        # If the transform is north-up (no rotation), use bounds-spanning grid.
        # Otherwise fall back to full affine mapping.
        if abs(float(transform0.b)) < 1e-12 and abs(float(transform0.d)) < 1e-12:
            x_axis = np.linspace(float(bounds.left), float(bounds.right), w, dtype=np.float32)
            y_axis = np.linspace(float(bounds.top), float(bounds.bottom), h, dtype=np.float32)
            xw, yw = np.meshgrid(x_axis, y_axis)

            # Define an approximate transform for the downsampled grid.
            # Note: This maps pixel-corner space; xw/yw are vertex coordinates spanning bounds.
            transform = Affine(
                (float(bounds.right) - float(bounds.left)) / float(w),
                0.0,
                float(bounds.left),
                0.0,
                (float(bounds.bottom) - float(bounds.top)) / float(h),
                float(bounds.top),
            )
        else:
            x_scale = float(w0) / float(w)
            y_scale = float(h0) / float(h)
            transform = transform0 * Affine.scale(x_scale, y_scale)
            xw, yw = _grid_world_xy(transform, h, w)

    x = xw.ravel().astype(np.float32)
    y = yw.ravel().astype(np.float32)

    if origin_xy is not None:
        ox, oy = origin_xy
        x = x - float(ox)
        y = y - float(oy)

    # Keep z and faces/colors from base mesh
    mesh_world = dict(mesh)
    mesh_world["x"] = x
    mesh_world["y"] = y
    mesh_world["transform"] = transform
    mesh_world["world_center"] = (
        float(xw.mean() - (origin_xy[0] if origin_xy else 0.0)),
        float(yw.mean() - (origin_xy[1] if origin_xy else 0.0)),
    )
    return mesh_world


def _merge_meshes_for_glb(meshes: list[dict]) -> dict:
    """Merge multiple terrain meshes into one for GLB export."""
    if not meshes:
        raise ValueError("No meshes to merge")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    is_: list[np.ndarray] = []
    js: list[np.ndarray] = []
    ks: list[np.ndarray] = []
    rgbs: list[np.ndarray] = []
    v_offset = 0
    for m in meshes:
        x = np.asarray(m["x"], dtype=np.float32)
        y = np.asarray(m["y"], dtype=np.float32)
        z = np.asarray(m["z"], dtype=np.float32)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        i = np.asarray(m["i"], dtype=np.uint32) + v_offset
        j = np.asarray(m["j"], dtype=np.uint32) + v_offset
        k = np.asarray(m["k"], dtype=np.uint32) + v_offset
        is_.append(i)
        js.append(j)
        ks.append(k)
        if "flat_rgb" in m:
            rgbs.append(np.asarray(m["flat_rgb"], dtype=np.uint8))
        else:
            # reconstruct from vertexcolor strings
            import re

            rgb_pattern = re.compile(r"rgb\((\d+),(\d+),(\d+)\)")
            colors = []
            for vc in m["vertexcolor"]:
                mm = rgb_pattern.match(vc)
                if mm:
                    colors.append([int(mm.group(1)), int(mm.group(2)), int(mm.group(3))])
                else:
                    colors.append([128, 128, 128])
            rgbs.append(np.array(colors, dtype=np.uint8))
        v_offset += int(x.shape[0])
    merged = {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "z": np.concatenate(zs),
        "i": np.concatenate(is_),
        "j": np.concatenate(js),
        "k": np.concatenate(ks),
        "flat_rgb": np.concatenate(rgbs),
        "vertexcolor": ["rgb(0,0,0)"] * int(np.concatenate(xs).shape[0]),
    }
    return merged


def _cache_key(tile_id: str, method: str, **kwargs) -> tuple:
    """Build a deterministic cache key for segmentation outputs."""
    return (
        tile_id,
        method,
        kwargs.get("patch_size"),
        kwargs.get("stride"),
        kwargs.get("sam2_cfg"),
        kwargs.get("sam2_checkpoint"),
        kwargs.get("sam2_points_per_side"),
        kwargs.get("sam2_pred_iou_thresh"),
        kwargs.get("sam2_stability_score_thresh"),
        kwargs.get("sam2_min_mask_region_area"),
        kwargs.get("sam2_multimask_output"),
        kwargs.get("sam2_tile_size"),
        kwargs.get("sam2_overlap"),
        kwargs.get("sam2_prompt_score_thresh"),
        kwargs.get("sam2_prompt_with_baseline"),
    )


def _check_cached_segmentation(tile_id: str, method: str, key_hash: str) -> Optional[str]:
    """Check if segmentation already exists on disk (persists across app restarts)."""
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_{method}_{key_hash}_segmentation.png")
    if os.path.exists(seg_output_path):
        return seg_output_path
    return None


def clear_app_caches() -> None:
    """Clear Streamlit's cache and relevant session state keys."""
    st.cache_data.clear()
    st.cache_resource.clear()
    for key in [
        "cached_area",
        "cached_baseline",
        "cached_model",
        "cached_postproc",
        "cached_postproc_key",
        "recon_cache",
        "processing_log",
    ]:
        st.session_state.pop(key, None)


def run_segmentation(
    ortho_tif_path: str,
    tile_id: str,
    method: str,
    patch_size: int,
    stride: int,
    sam2_cfg: str,
    sam2_checkpoint: str,
    sam2_points_per_side: int,
    sam2_pred_iou_thresh: float,
    sam2_stability_score_thresh: float,
    sam2_min_mask_region_area: int,
    sam2_multimask_output: bool,
    bypass_cache: bool = False,
    baseline_mask: Optional[np.ndarray] = None,
    baseline_gdf: Optional[gpd.GeoDataFrame] = None,
    sam2_prompt_with_baseline: bool = False,
    verbose_logs: bool = False,
) -> str:
    """Run the selected segmentation model and cache outputs per tile/model.
    
    Checks GCS cache, then disk cache, then session cache. Uploads results to GCS.
    """
    method_for_cache = method
    if method == "sam2" and sam2_prompt_with_baseline:
        method_for_cache = "sam2_prompt"

    # Use GPU-optimal settings in cache key (2048/64 for 16GB VRAM) so Cloud Run
    # (CPU-only) can load precomputed GPU results. The actual inference will still
    # auto-tune, but the cache lookup uses these fixed values.
    key = _cache_key(
        tile_id,
        method_for_cache,
        patch_size=patch_size,
        stride=stride,
        sam2_cfg=sam2_cfg,
        sam2_checkpoint=sam2_checkpoint,
        sam2_points_per_side=sam2_points_per_side,
        sam2_pred_iou_thresh=sam2_pred_iou_thresh,
        sam2_stability_score_thresh=sam2_stability_score_thresh,
        sam2_min_mask_region_area=sam2_min_mask_region_area,
        sam2_multimask_output=sam2_multimask_output,
        sam2_tile_size=2048,
        sam2_overlap=64,
        sam2_prompt_score_thresh=0.35,
        sam2_prompt_with_baseline=sam2_prompt_with_baseline,
    )

    key_bytes = str(key).encode("utf-8")
    key_hash = hashlib.sha1(key_bytes).hexdigest()[:10]
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_{method_for_cache}_{key_hash}_segmentation.png")

    if not bypass_cache:
        # Check GCS cache first (cloud-resident, shared across all instances)
        if download_segmentation_from_gcs(tile_id, method_for_cache, key_hash, seg_output_path, verbose=False):
            log_step("Segmentation reused from cache")
            return seg_output_path
        
        # Check disk cache (survives app restart)
        disk_cached = _check_cached_segmentation(tile_id, method_for_cache, key_hash)
        if disk_cached:
            log_step("Segmentation reused from cache")
            return disk_cached

        # Check session cache (faster, but lost on rerun)
        cache = st.session_state.setdefault("seg_cache", {})
        cached_path = cache.get(key)
        if cached_path and os.path.exists(cached_path):
            log_step("Segmentation reused from cache")
            return cached_path
    else:
        cache = st.session_state.setdefault("seg_cache", {})

    # Compute segmentation (expensive!)
    log_step("Running segmentation")
    if method == "unet":
        unet_patch_inference_segmentation(ortho_tif_path, seg_output_path)
    elif method == "smp":
        smp_inference_segmentation(
            ortho_tif_path,
            seg_output_path,
            patch_size=patch_size,
            stride=stride,
        )
    elif method == "sam2":
        prompt_boxes = None
        if sam2_prompt_with_baseline and baseline_gdf is not None:
            try:
                with rasterio.open(ortho_tif_path) as src:
                    inv = ~src.transform
                    w, h = int(src.width), int(src.height)
                    pixel_area_units = float(abs(src.transform.a * src.transform.e))

                boxes = []
                # Sort largest-first to prioritize major buildings if we need to cap.
                # Filter tiny footprints to reduce prompt spam.
                geoms = baseline_gdf.geometry
                for geom in geoms:
                    if geom is None or geom.is_empty:
                        continue
                    try:
                        # Rough pixel-area estimate in CRS units
                        if pixel_area_units > 0:
                            area_px = float(geom.area) / pixel_area_units
                            if area_px < 120:
                                continue
                    except Exception:
                        pass

                    minx, miny, maxx, maxy = geom.bounds
                    # Convert world bounds -> pixel bounds
                    c0, r0 = inv * (minx, maxy)
                    c1, r1 = inv * (maxx, miny)
                    x0 = int(np.floor(min(c0, c1)))
                    y0 = int(np.floor(min(r0, r1)))
                    x1 = int(np.ceil(max(c0, c1)))
                    y1 = int(np.ceil(max(r0, r1)))
                    # Clip to image
                    x0 = max(0, min(w - 1, x0))
                    y0 = max(0, min(h - 1, y0))
                    x1 = max(1, min(w, x1))
                    y1 = max(1, min(h, y1))
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        continue
                    boxes.append((x0, y0, x1, y1, float(getattr(geom, "area", 0.0))))

                if boxes:
                    boxes.sort(key=lambda t: t[4], reverse=True)
                    # Hard cap; segmentation.py also caps per-tile
                    boxes = boxes[:2000]
                    prompt_boxes = np.array([[b[0], b[1], b[2], b[3]] for b in boxes], dtype=np.float32)
            except Exception:
                prompt_boxes = None

        sam2_inference_segmentation(
            ortho_tif_path,
            seg_output_path,
            model_cfg=sam2_cfg,
            checkpoint=sam2_checkpoint,
            points_per_side=sam2_points_per_side,
            pred_iou_thresh=sam2_pred_iou_thresh,
            stability_score_thresh=sam2_stability_score_thresh,
            min_mask_region_area=sam2_min_mask_region_area,
            multimask_output=sam2_multimask_output,
            prompt_baseline_mask=(baseline_mask if sam2_prompt_with_baseline else None),
            prompt_boxes=prompt_boxes,
            prompt_score_thresh=0.35,
        )
    else:
        raise ValueError(f"Unknown segmentation method: {method}")

    # Upload to GCS cache for reuse
    upload_segmentation_to_gcs(seg_output_path, tile_id, method_for_cache, key_hash, verbose=verbose_logs)
    
    cache[key] = seg_output_path
    return seg_output_path


@st.cache_data(show_spinner=False)
def _load_ortho_rgb_array(tif_path: str) -> np.ndarray:
    """Load GeoTIFF RGB data into a NumPy array for caching."""
    with rasterio.open(tif_path) as src:
        arr = src.read()
        if arr.shape[0] >= 3:
            rgb = arr[:3]
        else:
            # Single-band: replicate to 3 channels
            rgb = np.repeat(arr[0:1], 3, axis=0)
        rgb = np.transpose(rgb, (1, 2, 0))
        # Normalize to 0-255 for display
        rgb = rgb.astype(np.float32)
        rgb -= rgb.min()
        if rgb.max() > 0:
            rgb /= rgb.max()
        rgb = (rgb * 255).astype(np.uint8)
    return rgb


def load_ortho_as_image(tif_path: str) -> Image.Image:
    """Load a GeoTIFF as an RGB PIL image for display."""
    rgb = _load_ortho_rgb_array(tif_path)
    return Image.fromarray(rgb)


def _overlay_mask_on_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (235, 95, 60),
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a boolean mask onto an RGB image (uint8)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be HxWx3")
    out = rgb.astype(np.float32).copy()
    m = (mask > 0)
    for ch in range(3):
        out[..., ch][m] = (1.0 - float(alpha)) * out[..., ch][m] + float(alpha) * float(color[ch])
    return np.clip(out, 0, 255).astype(np.uint8)


def _height_vertex_colors(z: np.ndarray) -> list[str]:
    """Create subtle grayscale vertex colors from heights."""
    zf = np.asarray(z, dtype=np.float32)
    z_min = float(np.nanmin(zf))
    z_max = float(np.nanmax(zf))
    denom = (z_max - z_min) if (z_max - z_min) > 1e-6 else 1.0
    t = np.clip((zf - z_min) / denom, 0.0, 1.0)
    g = (40.0 + 180.0 * t).astype(np.uint8)
    return [f"rgb({int(v)},{int(v)},{int(v)})" for v in g]


def main() -> None:
    st.set_page_config(page_title="CityLens", layout="wide", initial_sidebar_state="expanded")

    st.markdown(
        """
        <style>
          /* Reduce Streamlit chrome (keep header so sidebar can re-open) */
          #MainMenu {visibility: hidden;}
          footer {visibility: hidden;}

          /* Tighten sidebar spacing a bit */
          section[data-testid="stSidebar"] > div { padding-top: 0.75rem; }

          /* Sticky top bar */
          .citylens-topbar {
            position: sticky;
            top: 0;
            z-index: 1000;
            background: var(--background-color);
            border-bottom: 1px solid rgba(49,51,63,0.15);
            padding: 0.5rem 0.25rem;
            margin-bottom: 0.75rem;
          }
          .citylens-title { font-size: 1.15rem; font-weight: 700; }
          .citylens-muted { color: rgba(49,51,63,0.70); font-size: 0.9rem; }
          .citylens-status { font-weight: 600; font-size: 0.95rem; }

                    /* Bigger in-canvas section titles ("applet" titles) */
                    div[data-testid="stAppViewContainer"] .main h2 { font-size: 1.6rem; line-height: 1.2; }
                    div[data-testid="stAppViewContainer"] .main h3 { font-size: 1.25rem; line-height: 1.25; }
                    div[data-testid="stAppViewContainer"] .main h4 { font-size: 1.10rem; line-height: 1.25; }

                    /* Slightly larger tab labels */
                    div[data-testid="stTabs"] button[role="tab"] p { font-size: 1.00rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Global UI state
    # ------------------------------------------------------------------
    st.session_state.setdefault("status", "Idle")
    st.session_state.setdefault("last_analysis_key", None)

    # ------------------------------------------------------------------
    # Left panel (controls)
    # ------------------------------------------------------------------
    default_address = ""
    precomputed_addresses = _load_precomputed_addresses()

    st.sidebar.markdown("### 📍 Location")
    cached_area = st.session_state.get("cached_area")
    has_cached = cached_area is not None and cached_area.get("tile_id")
    # Start blank by default (simpler first-load UX)
    _addr_value = st.session_state.get("_citylens_address", default_address)
    st.session_state.setdefault("recent_addresses", [])
    current_location = "Enter an address" if not (_addr_value or "").strip() else (_addr_value.strip().split(",")[0])
    st.sidebar.markdown(f"**{current_location}**")

    with st.sidebar.expander("Location", expanded=not has_cached):
        # Single dropdown for Featured + Recent (Featured first, then Recent)
        featured_pairs: list[tuple[str, str]] = []
        if precomputed_addresses:
            for group, entries in precomputed_addresses.items():
                for entry in entries:
                    addr = entry.get("address")
                    if not addr:
                        continue
                    label = entry.get("label")
                    display_label = label or addr
                    featured_pairs.append((f"Featured: {group}: {display_label}", addr))

        recent_pairs: list[tuple[str, str]] = [(f"Recent: {a}", a) for a in st.session_state.get("recent_addresses", []) if a]

        preset_pairs = featured_pairs + recent_pairs
        preset_labels = ["(none)"] + [p[0] for p in preset_pairs]
        preset_choice = st.selectbox(
            "Featured + recent",
            options=preset_labels,
            index=0,
            help="Featured addresses first, then your recent addresses",
        )

        if preset_choice != "(none)":
            address_default = dict(preset_pairs).get(preset_choice, _addr_value)
        else:
            address_default = _addr_value
        address = st.text_input("Address", value=address_default, placeholder="Enter an address")
        st.session_state["_citylens_address"] = address

        with st.expander("Technical details", expanded=False):
            st.caption("Tile IDs and local cache paths")
            st.write(f"Data directory: {DATA_DIR}")
            # GCS status indicator for debugging
            gcs_client = _get_gcs_client()
            if gcs_client:
                st.success(f"GCS: connected (project={gcs_client.project}, bucket={GCS_BUCKET})")
            else:
                st.error(f"GCS: not available (bucket={GCS_BUCKET})")

    address_entered = bool((address or "").strip())
    if not address_entered:
        return

    # Determine whether the tile is already resolved in this session.
    cached_area = st.session_state.get("cached_area")
    has_cached = cached_area is not None and cached_area.get("tile_id")

    disable_gpu_env = str(os.environ.get("CITYLENS_DISABLE_GPU", "")).strip().lower() in ("1", "true", "yes")
    gpu_available = bool(torch.cuda.is_available()) and not disable_gpu_env

    # Minimal defaults (used when controls are hidden)
    bypass_seg_cache = False
    verbose_logs = False

    # Defaults per quality mode
    quality_mode = "Recommended"
    method = "sam2"
    patch_size = 512
    stride = 256
    sam2_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
    sam2_checkpoint = "sam2.1_hiera_small.pt"
    sam2_points_per_side = 64
    sam2_pred_iou_thresh = 0.70
    sam2_stability_score_thresh = 0.90
    sam2_min_mask_region_area = 120
    sam2_multimask_output = True
    sam2_prompt_with_baseline = True

    # Safe default: prior to tile resolution we can't run/compare model segmentation.
    # This is overridden later once a tile is resolved and controls are rendered.
    run_model_segmentation = False

    # Refinement defaults
    postproc_min_area = 10.0
    enable_lidar_filter = True
    remove_thin_artifacts = True
    constrain_to_baseline = True
    baseline_buffer_m = 10.0
    enable_postproc = True
    morph_kernel = 5
    postproc_min_rect = 0.25
    lidar_min_height = 2.0
    lidar_max_std = 8.0
    lidar_min_valid = 0.3

    # Helper: compute + download the expected cached segmentation for this tile.
    def _try_load_cached_segmentation_for_tile(tile_id: str) -> Optional[dict]:
        method_for_cache = "sam2_prompt"
        # IMPORTANT: keep this aligned with the precompute script so CPU-only
        # instances (Cloud Run) can reliably find GPU-precomputed artifacts.
        fixed_patch = 512
        fixed_stride = 256
        fixed_sam2_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        fixed_sam2_checkpoint = "sam2.1_hiera_small.pt"
        fixed_points_per_side = 64
        fixed_pred_iou = 0.70
        fixed_stability = 0.90
        fixed_min_region = 120
        fixed_multimask = True
        key = _cache_key(
            tile_id,
            method_for_cache,
            patch_size=fixed_patch,
            stride=fixed_stride,
            sam2_cfg=fixed_sam2_cfg,
            sam2_checkpoint=fixed_sam2_checkpoint,
            sam2_points_per_side=fixed_points_per_side,
            sam2_pred_iou_thresh=fixed_pred_iou,
            sam2_stability_score_thresh=fixed_stability,
            sam2_min_mask_region_area=fixed_min_region,
            sam2_multimask_output=fixed_multimask,
            sam2_tile_size=2048,
            sam2_overlap=64,
            sam2_prompt_score_thresh=0.35,
            sam2_prompt_with_baseline=True,
        )
        key_hash = hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:10]
        seg_path = os.path.join(DATA_DIR, f"{tile_id}_{method_for_cache}_{key_hash}_segmentation.png")
        ok = os.path.exists(seg_path) or download_segmentation_from_gcs(tile_id, method_for_cache, key_hash, seg_path, verbose=False)
        if not ok:
            return None
        try:
            seg_img = Image.open(seg_path)
            seg_mask = np.array(seg_img.convert("L")) > 127
        except Exception:
            return None
        st.session_state.setdefault("seg_cache", {})[key] = seg_path
        return {"seg_path": seg_path, "seg_mask": seg_mask, "method": method_for_cache, "quality_mode": "Cached (GCS)"}

    # Only render the heavier controls once we have a resolved tile in session.
    if has_cached:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔎 Analysis Mode")
        st.sidebar.caption("Default output uses NYS building footprints (county GDBs).")

        seg_available_from_cache = bool(st.session_state.get("cached_model") is not None)
        if not seg_available_from_cache:
            try:
                tile_id_probe = cached_area.get("tile_id")
                cached_from_gcs = _try_load_cached_segmentation_for_tile(str(tile_id_probe))
                seg_available_from_cache = bool(cached_from_gcs is not None)
                if cached_from_gcs is not None and st.session_state.get("cached_model") is None:
                    st.session_state.cached_model = cached_from_gcs
            except Exception:
                seg_available_from_cache = False

        if not gpu_available and not seg_available_from_cache:
            st.sidebar.warning("⚠️ No GPU detected and no cached segmentation found.")
            st.sidebar.info("Segmentation is disabled. Baseline-only analysis will run.")

        precomputed_segmentation = bool(not gpu_available and seg_available_from_cache)
        if precomputed_segmentation:
            st.sidebar.checkbox(
                "Also run model segmentation (compare)",
                value=True,
                disabled=True,
                help="Using cached segmentation from GCS (GPU not available).",
            )
            st.sidebar.radio(
                "Detail level",
                options=["Recommended", "Fast (CPU)", "High Quality (SAM2)"],
                index=0,
                label_visibility="collapsed",
                disabled=True,
                help="Precomputed segmentation is loaded; settings are locked.",
            )
            quality_mode = st.session_state.get("cached_model", {}).get("quality_mode", "Cached (GCS)")
            run_model_segmentation = False
        elif gpu_available:
            run_model_segmentation = st.sidebar.checkbox(
                "Also run model segmentation (compare)",
                value=bool(seg_available_from_cache),
                help="Runs SAM2/U-Net and compares its footprints to the NYS baseline.",
            )
        else:
            run_model_segmentation = False

        if run_model_segmentation:
            quality_mode = st.sidebar.radio(
                "Detail level",
                options=["Recommended", "Fast (CPU)", "High Quality (SAM2)"],
                index=0,
                label_visibility="collapsed",
            )

            if quality_mode == "Fast (CPU)":
                method = "unet"
                patch_size = 512
                stride = 256
            elif quality_mode == "High Quality (SAM2)":
                method = "sam2"
                sam2_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
                sam2_checkpoint = "sam2.1_hiera_large.pt"
                sam2_points_per_side = 96
                sam2_pred_iou_thresh = 0.75
                sam2_stability_score_thresh = 0.92
                sam2_min_mask_region_area = 120
                sam2_multimask_output = True

    # Post-processing knobs should be available even on CPU-only (and even before
    # first run), so users can tune cleanup without needing a GPU.
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧹 Post-processing")
    with st.sidebar.expander("Post-processing", expanded=False):
        postproc_min_area = st.slider(
            "Minimum building size (m²)",
            min_value=0.0,
            max_value=250.0,
            value=float(postproc_min_area),
            step=1.0,
            help="Filters out very small rooftop fragments.",
        )
        enable_lidar_filter = st.checkbox(
            "Snap to LiDAR geometry",
            value=bool(enable_lidar_filter),
            help="Uses LiDAR height stats to suppress low/noisy regions.",
        )
        remove_thin_artifacts = st.checkbox(
            "Remove thin artifacts",
            value=bool(remove_thin_artifacts),
            help="Stronger cleanup that removes skinny spurs and holes.",
        )
        constrain_to_baseline = st.checkbox(
            "Constrain model to baseline",
            value=bool(constrain_to_baseline),
            help="Mask out model predictions far from NYS baseline footprints. Use for change detection or refinement.",
        )
        baseline_buffer_m = (
            st.slider(
                "Baseline buffer (m)",
                min_value=0.0,
                max_value=50.0,
                value=float(baseline_buffer_m),
                step=1.0,
                help="Keep model predictions within this distance of baseline footprints (only if constrain is enabled).",
            )
            if constrain_to_baseline
            else float(baseline_buffer_m)
        )

    enable_postproc = True
    if remove_thin_artifacts:
        morph_kernel = 5
        postproc_min_rect = 0.25
    else:
        morph_kernel = 3
        postproc_min_rect = 0.20

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ▶️ Run")
    analysis_key = (
        (address or "").strip(),
        bool(run_model_segmentation),
        quality_mode,
    )
    cached_area = st.session_state.get("cached_area")
    has_cached = cached_area is not None and cached_area.get("tile_id")
    is_same = st.session_state.get("last_analysis_key") == analysis_key
    button_label = "Update View" if (has_cached and is_same) else "Analyze Area"
    run_clicked = st.sidebar.button(button_label, disabled=not bool((address or "").strip()))

    if has_cached:
        st.sidebar.markdown("---")
        with st.sidebar.expander("Advanced (for technical users)", expanded=False):
            st.caption("You typically don't need these.")
            bypass_seg_cache = st.checkbox("Bypass segmentation cache", value=False)
            verbose_logs = st.checkbox("Verbose logs", value=False)
            method = st.selectbox(
                "Model override",
                ["unet", "smp", "sam2"],
                format_func=lambda x: {"unet": "U-Net (custom)", "smp": "U-Net (SMP)", "sam2": "SAM2"}[x],
                index=["unet", "smp", "sam2"].index(method),
            )
            patch_size = st.number_input("Patch size (unet/smp)", min_value=64, max_value=1024, value=int(patch_size), step=64)
            stride = st.number_input("Stride (unet/smp)", min_value=32, max_value=1024, value=int(stride), step=32)
            with st.expander("SAM2 override", expanded=False):
                sam2_cfg = st.text_input("SAM2 config", value=sam2_cfg)
                sam2_checkpoint = st.text_input("SAM2 checkpoint", value=sam2_checkpoint)
                sam2_points_per_side = st.number_input("Points per side", min_value=4, max_value=256, value=int(sam2_points_per_side), step=4)
                sam2_pred_iou_thresh = st.number_input("Pred IoU threshold", min_value=0.4, max_value=0.9, value=float(sam2_pred_iou_thresh), step=0.01, format="%.2f")
                sam2_stability_score_thresh = st.number_input("Stability score threshold", min_value=0.7, max_value=0.95, value=float(sam2_stability_score_thresh), step=0.01, format="%.2f")
                sam2_min_mask_region_area = st.number_input("Min mask region area (px)", min_value=0, max_value=50000, value=int(sam2_min_mask_region_area), step=10)
                sam2_multimask_output = st.checkbox("Multi-mask output", value=bool(sam2_multimask_output))
                sam2_prompt_with_baseline = st.checkbox(
                    "Prompt with baseline mask (experimental)",
                    value=bool(sam2_prompt_with_baseline),
                    help="Uses NYS baseline footprints as SAM2 mask prompts for higher precision (especially for removals). Cached separately as sam2_prompt.",
                )

            with st.expander("Refinement override", expanded=False):
                enable_postproc = st.checkbox("Enable post-processing", value=bool(enable_postproc))
                postproc_min_rect = st.number_input("Min rectangularity", min_value=0.0, max_value=1.0, value=float(postproc_min_rect), step=0.01, format="%.2f")
                morph_kernel = st.selectbox("Morphology kernel (px)", options=[3, 5, 7], index=[3, 5, 7].index(int(morph_kernel)))
                if enable_lidar_filter:
                    lidar_min_height = st.number_input("Min median height (m)", min_value=0.0, max_value=50.0, value=float(lidar_min_height), step=0.1, format="%.1f")
                    lidar_max_std = st.number_input("Max height std (m)", min_value=0.0, max_value=50.0, value=float(lidar_max_std), step=0.5, format="%.1f")
                    lidar_min_valid = st.number_input("Min fraction valid", min_value=0.0, max_value=1.0, value=float(lidar_min_valid), step=0.05, format="%.2f")

            if st.button("Clear cached data"):
                clear_app_caches()
                st.success("Cache cleared")

    # ------------------------------------------------------------------
    # Top bar (global context)
    # ------------------------------------------------------------------
    location_label = "Enter an address" if not (address or "").strip() else (address.strip().split(",")[0])
    status = st.session_state.get("status", "Idle")
    with st.container():
        st.markdown('<div class="citylens-topbar">', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.2, 2.2, 1.0])
        with c1:
            st.markdown('<div class="citylens-title">CityLens</div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="citylens-muted">{location_label}</div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="citylens-status">{status}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Single, clean status indicator (details go to QA/Technical).
    status_line = st.empty()
    status_progress = st.empty()

    def _set_status(msg: str, *, progress: Optional[float] = None) -> None:
        st.session_state["status"] = msg
        if msg:
            status_line.caption(msg)
        else:
            status_line.empty()
        if progress is None:
            status_progress.empty()
        else:
            status_progress.progress(min(max(float(progress), 0.0), 1.0))

    # Initialize session state
    st.session_state.setdefault("cached_area", None)      # {tile_id, ortho_tif_path, lidar_path, pixel_size_m, dsm_transform}
    st.session_state.setdefault("cached_baseline", None)  # {mask, gdf}
    st.session_state.setdefault("cached_model", None)     # {seg_path, seg_mask, method}

    # Run analysis (downloads data + loads baseline; optionally runs model)
    analysis_failed = False
    if run_clicked:
        try:
            clear_processing_log()
            _set_status("Analyzing area…", progress=0.05)
            tile_id, lidar_path, ortho_tif_path = prepare_tile_for_address(address)
            _set_status("Analyzing area…", progress=0.25)

            # Ensure NYC baseline datasets exist (lazy download/extract)
            _set_status("Analyzing area…", progress=0.35)
            gdbs = _discover_local_nyc_footprints_gdbs()
            if not gdbs:
                raise RuntimeError(
                    "NYC county building footprints datasets not found in data/. "
                    "Run: venv/bin/python scripts/download_reference_data.py --nyc-counties"
                )
            gdb_paths = tuple(gdbs.values())
            gdb_mtimes = tuple((os.path.getmtime(p) if os.path.exists(p) else 0.0) for p in gdb_paths)

            log_step("Loading baseline building footprints")
            baseline = _load_nys_baseline_footprints_for_tile(
                ortho_tif_path=ortho_tif_path,
                gdb_paths=gdb_paths,
                gdb_mtimes=gdb_mtimes,
            )
            _set_status("Analyzing area…", progress=0.55)

            with rasterio.open(ortho_tif_path) as src:
                dsm_transform = src.transform
                pixel_size_m = src.res[0]

            st.session_state.cached_area = {
                "tile_id": tile_id,
                "ortho_tif_path": ortho_tif_path,
                "lidar_path": lidar_path,
                "pixel_size_m": pixel_size_m,
                "dsm_transform": dsm_transform,
            }
            st.session_state.cached_baseline = baseline

            # If GPU is unavailable, try to load cached segmentation from GCS for this tile.
            if not gpu_available:
                cached = _try_load_cached_segmentation_for_tile(str(tile_id))
                if cached is not None:
                    st.session_state.cached_model = cached
                    st.session_state.pop("cached_postproc", None)
                    st.session_state.pop("cached_postproc_key", None)
                    log_step("Segmentation reused from cache")
            _set_status("Analyzing area…", progress=0.70)

            # Optional model segmentation (independent of adjacent tiles)
            if run_model_segmentation and gpu_available:
                _set_status("Analyzing area…", progress=0.80)
                seg_path = run_segmentation(
                    ortho_tif_path,
                    tile_id,
                    method,
                    patch_size,
                    stride,
                    sam2_cfg,
                    sam2_checkpoint,
                    sam2_points_per_side,
                    sam2_pred_iou_thresh,
                    sam2_stability_score_thresh,
                    sam2_min_mask_region_area,
                    sam2_multimask_output,
                    bypass_cache=bool(bypass_seg_cache),
                    baseline_mask=baseline.get("mask") if isinstance(baseline, dict) else None,
                    baseline_gdf=baseline.get("gdf") if isinstance(baseline, dict) else None,
                    sam2_prompt_with_baseline=bool(sam2_prompt_with_baseline),
                    verbose_logs=bool(verbose_logs),
                )
                _set_status("Analyzing area…", progress=0.90)

                seg_img = Image.open(seg_path)
                seg_mask = np.array(seg_img.convert("L")) > 127
                st.session_state.cached_model = {
                    "seg_path": seg_path,
                    "seg_mask": seg_mask,
                    "method": method,
                    "quality_mode": quality_mode,
                }
                # Invalidate post-processing cache when the underlying segmentation changes
                st.session_state.pop("cached_postproc", None)
                st.session_state.pop("cached_postproc_key", None)
            elif st.session_state.get("cached_model") is None:
                st.session_state.cached_model = None

            st.session_state["last_analysis_key"] = analysis_key
            _set_status("Analyzing area…", progress=0.95)
        except Exception as exc:
            analysis_failed = True
            _set_status("Idle", progress=None)
            st.error(f"Error during segmentation: {exc}")

    # Display results if we have cached area context + baseline
    cached_area = st.session_state.get("cached_area")
    cached_baseline = st.session_state.get("cached_baseline")
    cached_model = st.session_state.get("cached_model")
    if cached_area is not None and cached_baseline is not None:
        tile_id = cached_area["tile_id"]
        ortho_tif_path = cached_area["ortho_tif_path"]
        lidar_path = cached_area["lidar_path"]
        pixel_size_m = cached_area["pixel_size_m"]
        dsm_transform = cached_area["dsm_transform"]

        baseline_mask = cached_baseline.get("mask")
        baseline_gdf = cached_baseline.get("gdf")

        seg_path = cached_model.get("seg_path") if cached_model else None
        seg_mask = cached_model.get("seg_mask") if cached_model else None
        seg_method = cached_model.get("method") if cached_model else "(disabled)"

        seg_img = Image.open(seg_path) if seg_path and os.path.exists(seg_path) else None
        ortho_img = load_ortho_as_image(ortho_tif_path)

        # Post-processing applies to model output only (baseline footprints are already vector-authoritative)
        postproc_mask: Optional[np.ndarray] = None
        qa_stats: dict = {}
        geojson_path: Optional[str] = None

        can_refine_model = bool(seg_mask is not None)
        if not can_refine_model:
            enable_postproc = False

        # Build postproc key to detect if filter settings have changed
        postproc_key = (
            tile_id,
            str(seg_path) if seg_path else "",
            float(postproc_min_area),
            float(postproc_min_rect),
            int(morph_kernel),
            enable_lidar_filter,
            float(lidar_min_height) if enable_lidar_filter else 0.0,
            float(lidar_max_std) if enable_lidar_filter else 0.0,
            float(lidar_min_valid) if enable_lidar_filter else 0.0,
            bool(constrain_to_baseline),
            float(baseline_buffer_m) if constrain_to_baseline else 0.0,
        )

        cached_postproc_key = st.session_state.get("cached_postproc_key")
        postproc_needs_recompute = (cached_postproc_key != postproc_key)
        should_run_postproc = bool(enable_postproc) and (run_clicked or postproc_needs_recompute)

        postproc_ran = False
        postproc_failed = False
        if should_run_postproc and seg_mask is not None:
            postproc_ran = True
            _set_status("Applying post-processing…", progress=None)
            log_step("Running post-processing")

            # Build DSM from LiDAR if enabled
            dsm: Optional[np.ndarray] = None
            if enable_lidar_filter and lidar_path and os.path.exists(lidar_path):
                try:
                    with rasterio.open(ortho_tif_path) as src:
                        dsm_shape = (src.height, src.width)
                    dsm = las_to_dsm(lidar_path, dsm_shape, dsm_transform)
                except Exception as e:
                    log_step(f"DSM build failed: {e}")

            try:
                postproc_mask, _, _, _, qa_stats = postprocess_mask(
                    seg_mask,
                    dsm_transform,
                    pixel_size_m,
                    morph_kernel=int(morph_kernel),
                    min_area_m2=float(postproc_min_area),
                    min_rectangularity=float(postproc_min_rect),
                    dsm=dsm if enable_lidar_filter else None,
                    min_height_m=float(lidar_min_height),
                    max_height_std_m=float(lidar_max_std),
                    min_fraction_valid=float(lidar_min_valid),
                )

                # Constrain model to baseline buffer (optional)
                if constrain_to_baseline and baseline_mask is not None:
                    try:
                        from scipy import ndimage

                        buffer_px = int(max(1, float(baseline_buffer_m) / float(pixel_size_m)))
                        buffered_baseline = ndimage.binary_dilation(baseline_mask, iterations=buffer_px)
                        postproc_mask = postproc_mask.astype(bool) & buffered_baseline
                        log_step(f"Constrained model to baseline (buffer: {baseline_buffer_m:.1f}m ≈ {buffer_px}px)")
                    except Exception as e:
                        log_step(f"Baseline constraint failed: {e}")

                # Export GeoJSON
                geojson_path = seg_path.replace(".png", "_buildings.geojson")
                change_added_geojson_path = None
                change_removed_geojson_path = None
                with rasterio.open(ortho_tif_path) as src:
                    from src.postprocess import mask_to_polygons, clean_polygons, export_geojson

                    polys = mask_to_polygons(postproc_mask, src.transform)
                    polys = clean_polygons(polys, postproc_min_area, pixel_size_m * 0.5)
                    export_geojson(polys, geojson_path, src.crs)

                    # Change detection vs baseline (raster diff -> polygons)
                    if baseline_mask is not None:
                        try:
                            model_for_change = postproc_mask.astype(bool)
                            base_for_change = baseline_mask.astype(bool)
                            added_mask = model_for_change & (~base_for_change)
                            removed_mask = base_for_change & (~model_for_change)

                            change_added_geojson_path = seg_path.replace(".png", "_changes_added.geojson")
                            change_removed_geojson_path = seg_path.replace(".png", "_changes_removed.geojson")

                            added_polys = mask_to_polygons(added_mask, src.transform)
                            added_polys = clean_polygons(added_polys, float(postproc_min_area), float(pixel_size_m) * 0.5)
                            export_geojson(added_polys, change_added_geojson_path, src.crs)

                            removed_polys = mask_to_polygons(removed_mask, src.transform)
                            removed_polys = clean_polygons(removed_polys, float(postproc_min_area), float(pixel_size_m) * 0.5)
                            export_geojson(removed_polys, change_removed_geojson_path, src.crs)
                        except Exception:
                            change_added_geojson_path = None
                            change_removed_geojson_path = None

                # Cache post-proc results
                st.session_state.cached_postproc = {
                    "postproc_mask": postproc_mask,
                    "qa_stats": qa_stats,
                    "geojson_path": geojson_path,
                    "change_added_geojson_path": change_added_geojson_path,
                    "change_removed_geojson_path": change_removed_geojson_path,
                }
                st.session_state.cached_postproc_key = postproc_key
                log_step("Post-processing applied")
            except Exception as e:
                postproc_failed = True
                log_step(f"Post-processing error: {e}")
                postproc_mask = None
                qa_stats = {}
                geojson_path = None
                change_added_geojson_path = None
                change_removed_geojson_path = None
            finally:
                if st.session_state.get("status") == "Applying post-processing…":
                    _set_status("Ready", progress=None)
        elif "cached_postproc" in st.session_state:
            # Use cached post-proc results
            pp = st.session_state.cached_postproc
            postproc_mask = pp.get("postproc_mask")
            qa_stats = pp.get("qa_stats", {})
            geojson_path = pp.get("geojson_path")
            change_added_geojson_path = pp.get("change_added_geojson_path")
            change_removed_geojson_path = pp.get("change_removed_geojson_path")

        # Keep status stable if the user refreshes with cached outputs
        if st.session_state.get("status") in {"Idle", "Fetching data"}:
            st.session_state["status"] = "Ready"

        if (run_clicked or postproc_ran) and not (analysis_failed or postproc_failed):
            _set_status("Analysis complete", progress=None)

        # ------------------------------------------------------------------
        # Main canvas (story tabs)
        # ------------------------------------------------------------------
        tab_overview, tab_changes, tab_terrain, tab_qa = st.tabs(["Overview", "Urban Change (2017 → 2024)", "3D Terrain", "QA"])

        rgb_arr = np.asarray(ortho_img)
        # Default overlays use NYS baseline
        model_mask_raw = seg_mask
        model_mask_refined = postproc_mask
        base_mask = baseline_mask if baseline_mask is not None else (model_mask_refined or model_mask_raw)

        with tab_overview:
            st.caption("Detected urban structure for this area, compared against historic building records.")
            overlay_alpha = st.slider("Overlay opacity", 0.05, 0.90, 0.45, 0.05)
            overlay_source = "Historic building footprints (2017)"
            if model_mask_raw is not None:
                overlay_source = st.selectbox(
                    "Reference layer",
                    options=["Historic building footprints (2017)", "Model (post-processed)", "Model (raw)"],
                    index=0,
                )
            if overlay_source == "Model (raw)":
                show_mask = model_mask_raw
            elif overlay_source == "Model (post-processed)":
                show_mask = model_mask_refined if model_mask_refined is not None else model_mask_raw
            else:
                show_mask = baseline_mask

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Orthophoto")
                st.image(ortho_img, use_container_width=True)
            with c2:
                st.subheader("Semantic overlay")
                overlay = _overlay_mask_on_rgb(rgb_arr, show_mask, alpha=float(overlay_alpha))
                st.image(Image.fromarray(overlay), use_container_width=True)

        with tab_changes:
            st.subheader("Urban Change")
            st.caption(
                "This view highlights differences between historic building footprints (2017) and current observations "
                "from 2024 imagery and LiDAR. Differences may indicate new construction, demolition, or structural modifications."
            )

            if seg_mask is None:
                st.caption("Showing historic footprints only (no model comparison available).")
                baseline_overlay = _overlay_mask_on_rgb(rgb_arr, baseline_mask, alpha=0.45)
                st.image(Image.fromarray(baseline_overlay), use_container_width=True)
            else:
                # Compute change masks
                model_refined = postproc_mask if postproc_mask is not None else seg_mask
                added_mask = (model_refined.astype(bool)) & (~baseline_mask.astype(bool))
                removed_mask = (baseline_mask.astype(bool)) & (~model_refined.astype(bool))

                # Change statistics
                c1, c2, c3 = st.columns(3)
                px_size_m = pixel_size_m
                added_px = int(np.sum(added_mask))
                removed_px = int(np.sum(removed_mask))
                added_area_m2 = float(added_px) * (px_size_m ** 2)
                removed_area_m2 = float(removed_px) * (px_size_m ** 2)

                with c1:
                    st.metric("🟩 Added buildings", f"{added_px:,} px")
                with c2:
                    st.metric("🟥 Removed buildings", f"{removed_px:,} px")
                with c3:
                    st.metric("Total change (m²)", f"{added_area_m2 + removed_area_m2:,.0f}")

                # Toggles to control what to render; avoid double rendering by single composite
                show_added = st.checkbox("Show additions", value=True, help="Show newly detected buildings (green)")
                show_removed = st.checkbox("Show removals", value=True, help="Show removed baseline buildings (red)")

                # Build one composite image based on toggles
                composite_rgb = rgb_arr.astype(np.float32).copy()
                if show_added:
                    composite_rgb[added_mask] = 0.50 * composite_rgb[added_mask] + 0.50 * np.array([0, 255, 0], dtype=np.float32)
                if show_removed:
                    composite_rgb[removed_mask] = 0.50 * composite_rgb[removed_mask] + 0.50 * np.array([255, 0, 0], dtype=np.float32)
                composite_img = Image.fromarray(np.clip(composite_rgb, 0, 255).astype(np.uint8))
                caption_bits = []
                if show_added:
                    caption_bits.append("green = added")
                if show_removed:
                    caption_bits.append("red = removed")
                if caption_bits:
                    st.caption("Overlaid changes: " + ", ".join(caption_bits) + " (vs NYS baseline)")
                st.image(composite_img, use_container_width=True)

        with tab_terrain:
            st.subheader("Textured DSM")
            st.caption("Reconstructed urban surface")
            c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.0, 1.2])
            with c1:
                terrain_texture = st.checkbox("Ortho texture", value=True)
            with c2:
                terrain_semantic = st.checkbox("Semantic coloring", value=True)
            with c3:
                # Only show change coloring option if segmentation exists
                terrain_changes = False
                if seg_mask is not None:
                    terrain_changes = st.checkbox("Changes coloring", value=False, help="Colorize by added/removed (green/red)")
            with c4:
                terrain_z_exag = st.slider("Vertical exaggeration", 0.1, 10.0, 1.5, 0.1)

            # Build 3D terrain for current tile
            if not (ortho_tif_path and lidar_path and os.path.exists(ortho_tif_path) and os.path.exists(lidar_path)):
                st.info("3D terrain needs both orthophoto and LiDAR.")
            else:
                target_grid = 256
                origin_xy: Optional[tuple[float, float]] = None
                try:
                    with rasterio.open(ortho_tif_path) as src:
                        b = src.bounds
                        origin_xy = (float(b.left), float(b.bottom))
                except Exception:
                    origin_xy = None

                with st.spinner("Building 3D terrain..."):
                    m = _build_textured_terrain_preview_world(
                        ortho_tif_path=ortho_tif_path,
                        lidar_path=lidar_path,
                        target_grid=int(target_grid),
                        z_exaggeration=float(terrain_z_exag),
                        origin_xy=origin_xy,
                    )
                    meshes: list[dict] = []
                    if m is not None:
                        m["tile_id"] = tile_id
                        m["is_base"] = True
                        meshes.append(m)

                if not meshes:
                    st.info("Terrain preview unavailable (failed to build).")
                else:
                    fig = go.Figure()
                    for m in meshes:
                        is_base = bool(m.get("is_base"))

                        if terrain_texture:
                            colors = m["vertexcolor"]
                            flat_rgb = m.get("flat_rgb")
                        else:
                            colors = _height_vertex_colors(np.asarray(m["z"]))
                            # Build flat_rgb for optional semantic blending
                            g = np.array([int(c[4:-1].split(",")[0]) for c in colors], dtype=np.uint8)
                            flat_rgb = np.stack([g, g, g], axis=1)

                        # Apply change-based coloring if segmentation exists
                        if terrain_changes and is_base and seg_mask is not None:
                            model_refined = postproc_mask if postproc_mask is not None else seg_mask
                            added_mask = (model_refined.astype(bool)) & (~baseline_mask.astype(bool))
                            removed_mask = (baseline_mask.astype(bool)) & (~model_refined.astype(bool))
                            baseline_only = (baseline_mask.astype(bool)) & (~model_refined.astype(bool))
                            
                            # Create change-based RGB coloring for vertices
                            change_rgb = flat_rgb.astype(np.float32).copy()
                            
                            # Resample change masks to match vertex grid if needed
                            grid_shape = m.get("grid_shape", (256, 256))
                            if added_mask.shape != grid_shape:
                                # Resize masks to match grid
                                from scipy.ndimage import zoom as scipy_zoom
                                added_resized = scipy_zoom(added_mask.astype(float), 
                                                          (grid_shape[0] / added_mask.shape[0], 
                                                           grid_shape[1] / added_mask.shape[1]), 
                                                          order=0) > 0.5
                                removed_resized = scipy_zoom(removed_mask.astype(float), 
                                                            (grid_shape[0] / removed_mask.shape[0], 
                                                             grid_shape[1] / removed_mask.shape[1]), 
                                                            order=0) > 0.5
                                baseline_resized = scipy_zoom(baseline_only.astype(float), 
                                                             (grid_shape[0] / baseline_only.shape[0], 
                                                              grid_shape[1] / baseline_only.shape[1]), 
                                                             order=0) > 0.5
                                change_rgb_flat = change_rgb.reshape(-1, 3)
                                added_flat = added_resized.flatten()
                                removed_flat = removed_resized.flatten()
                                baseline_flat = baseline_resized.flatten()
                                
                                # Green for added, red for removed, gray for baseline-only
                                change_rgb_flat[added_flat] = 0.4 * change_rgb_flat[added_flat] + 0.6 * np.array([0, 200, 0])
                                change_rgb_flat[removed_flat] = 0.4 * change_rgb_flat[removed_flat] + 0.6 * np.array([200, 0, 0])
                                change_rgb_flat[baseline_flat] = 0.7 * change_rgb_flat[baseline_flat] + 0.3 * np.array([128, 128, 128])
                            else:
                                change_rgb_flat = change_rgb.reshape(-1, 3)
                                added_flat = added_mask.flatten()
                                removed_flat = removed_mask.flatten()
                                baseline_flat = baseline_only.flatten()
                                
                                # Green for added, red for removed, gray for baseline-only
                                change_rgb_flat[added_flat] = 0.4 * change_rgb_flat[added_flat] + 0.6 * np.array([0, 200, 0])
                                change_rgb_flat[removed_flat] = 0.4 * change_rgb_flat[removed_flat] + 0.6 * np.array([200, 0, 0])
                                change_rgb_flat[baseline_flat] = 0.7 * change_rgb_flat[baseline_flat] + 0.3 * np.array([128, 128, 128])
                            
                            # Convert back to rgb(r,g,b) format for plotly
                            colors = [f"rgb({int(c[0])},{int(c[1])},{int(c[2])})" for c in change_rgb_flat]
                        # Apply semantic coloring (baseline building overlay)
                        elif terrain_semantic and is_base and baseline_mask is not None:
                            colors = _blend_segmentation_overlay(
                                flat_rgb,
                                baseline_mask,
                                m["grid_shape"],
                                alpha=0.45,
                                color=(235, 95, 60),
                            )

                        fig.add_trace(
                            go.Mesh3d(
                                x=m["x"],
                                y=m["y"],
                                z=m["z"],
                                i=m["i"],
                                j=m["j"],
                                k=m["k"],
                                vertexcolor=colors,
                                flatshading=False,
                                lighting=dict(
                                    ambient=0.4,
                                    diffuse=0.6,
                                    specular=0.1,
                                    roughness=0.8,
                                    fresnel=0.1,
                                ),
                                lightposition=dict(x=1000, y=1000, z=2000),
                                name=m.get("tile_id", "Terrain"),
                            )
                        )


                    fig.update_layout(
                        title="3D Terrain",
                        scene=dict(
                            xaxis_title="X (m)",
                            yaxis_title="Y (m)",
                            zaxis_title="Z (m)",
                            aspectmode="data",
                            camera=dict(eye=dict(x=1.6, y=1.6, z=0.8)),
                        ),
                        width=None,
                        height=700,
                        showlegend=False,
                        margin=dict(l=0, r=0, t=40, b=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with tab_qa:
            st.subheader("Quality assurance")

            with st.expander("Processing details", expanded=False):
                logs = st.session_state.get("processing_log", [])
                if not logs:
                    st.caption("No processing steps recorded.")
                else:
                    for m in logs:
                        st.markdown(f"✓ {m}")

            # Metrics
            colA, colB, colC, colD = st.columns(4)
            with colA:
                st.metric("Tile", str(tile_id))
            with colB:
                st.metric("Mode", quality_mode)
            with colC:
                st.metric("Segmentation", seg_method)
            with colD:
                if postproc_mask is not None:
                    try:
                        from skimage.measure import label as _cc_label

                        n_buildings = int(np.max(_cc_label(postproc_mask.astype(np.uint8), connectivity=2)))
                        st.metric("Buildings (est.)", f"{n_buildings:,}")
                    except Exception:
                        st.metric("Buildings (est.)", "–")
                else:
                    st.metric("Buildings (est.)", "–")

            # Baseline coverage
            if baseline_mask is not None:
                total_px = int(baseline_mask.size)
                building_px = int(baseline_mask.sum())
                building_pct = 100.0 * building_px / max(total_px, 1)
                st.caption(f"Baseline building coverage: {building_pct:.1f}%")

            # Comparison metrics (if model exists)
            if seg_mask is not None and baseline_gdf is not None and len(baseline_gdf) > 0:
                try:
                    from shapely.ops import unary_union

                    with rasterio.open(ortho_tif_path) as src:
                        crs = src.crs

                    baseline_union = unary_union([g for g in baseline_gdf.geometry if g is not None and not g.is_empty])

                    model_for_compare = postproc_mask if postproc_mask is not None else seg_mask
                    # Convert model mask -> polygons in ortho CRS
                    from src.postprocess import mask_to_polygons, clean_polygons
                    polys = mask_to_polygons(model_for_compare, dsm_transform)
                    polys = clean_polygons(polys, float(postproc_min_area), float(pixel_size_m) * 0.5)
                    model_union = unary_union([p for p in polys if p is not None and not p.is_empty])

                    a_base = float(getattr(baseline_union, "area", 0.0) or 0.0)
                    a_model = float(getattr(model_union, "area", 0.0) or 0.0)
                    a_inter = float(baseline_union.intersection(model_union).area) if (a_base > 0 and a_model > 0) else 0.0
                    a_union = float(baseline_union.union(model_union).area) if (a_base > 0 or a_model > 0) else 0.0

                    iou = (a_inter / a_union) if a_union > 0 else 0.0
                    precision = (a_inter / a_model) if a_model > 0 else 0.0
                    recall = (a_inter / a_base) if a_base > 0 else 0.0

                    st.markdown("#### Baseline vs Model")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("IoU (area)", f"{iou:.3f}")
                    m2.metric("Precision (area)", f"{precision:.3f}")
                    m3.metric("Recall (area)", f"{recall:.3f}")
                except Exception as e:
                    st.warning(f"Comparison metrics failed: {e}")

            if baseline_gdf is not None and len(baseline_gdf) > 0:
                with st.expander("Export", expanded=False):
                    try:
                        baseline_geojson = baseline_gdf.to_json()
                        st.download_button(
                            "Download baseline footprints (GeoJSON)",
                            data=baseline_geojson,
                            file_name=f"{tile_id}_baseline_buildings.geojson",
                            mime="application/geo+json",
                        )
                    except Exception:
                        pass

                    if geojson_path and os.path.exists(geojson_path):
                        st.download_button(
                            "Download model footprints (GeoJSON)",
                            data=open(geojson_path, "r").read(),
                            file_name=os.path.basename(geojson_path),
                            mime="application/geo+json",
                        )

                    # Change detection exports (model vs NYS baseline)
                    if "change_added_geojson_path" in locals():
                        if change_added_geojson_path and os.path.exists(change_added_geojson_path):
                            st.download_button(
                                "Download changes: added (GeoJSON)",
                                data=open(change_added_geojson_path, "r").read(),
                                file_name=os.path.basename(change_added_geojson_path),
                                mime="application/geo+json",
                            )
                    if "change_removed_geojson_path" in locals():
                        if change_removed_geojson_path and os.path.exists(change_removed_geojson_path):
                            st.download_button(
                                "Download changes: removed (GeoJSON)",
                                data=open(change_removed_geojson_path, "r").read(),
                                file_name=os.path.basename(change_removed_geojson_path),
                                mime="application/geo+json",
                            )

                    st.download_button(
                        "Download height map (coming soon)",
                        data=b"",
                        file_name=f"{tile_id}_heightmap.csv",
                        mime="text/csv",
                        disabled=True,
                        help="Planned: export a gridded height map derived from LiDAR DSM.",
                    )
                    st.download_button(
                        "Download 3D mesh (coming soon)",
                        data=b"",
                        file_name=f"{tile_id}_terrain.glb",
                        mime="model/gltf-binary",
                        disabled=True,
                        help="Planned: export the stitched textured terrain as a GLB.",
                    )

            # LiDAR point cloud preview
            with st.expander("LiDAR point cloud", expanded=True):
                pc_df = None
                if lidar_path and os.path.exists(lidar_path):
                    pc_df = _load_point_cloud_preview(
                        lidar_path,
                        80000,
                        seed=0,
                        lidar_mtime=(os.path.getmtime(lidar_path) if os.path.exists(lidar_path) else None),
                    )
                if pc_df is None:
                    st.info("Point cloud preview unavailable.")
                else:
                    fig = go.Figure(
                        data=[
                            go.Scatter3d(
                                x=pc_df["x"],
                                y=pc_df["y"],
                                z=pc_df["z"],
                                mode="markers",
                                marker=dict(
                                    size=1.5,
                                    color=pc_df["z"],
                                    colorscale="Viridis",
                                    showscale=True,
                                    colorbar=dict(title="Height (m)"),
                                    opacity=0.7,
                                ),
                                hovertemplate="<b>Point</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}",
                                name="LiDAR",
                            )
                        ]
                    )
                    fig.update_layout(
                        title="LiDAR point cloud (height-colored)",
                        scene=dict(
                            xaxis_title="X (m)",
                            yaxis_title="Y (m)",
                            zaxis_title="Z (m)",
                            aspectmode="data",
                            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
                        ),
                        width=None,
                        height=600,
                        showlegend=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)


            with st.expander("Technical details", expanded=False):
                st.code(
                    f"Tile ID: {tile_id}\n"
                    f"LiDAR LAS: {lidar_path}\n"
                    f"Ortho TIF: {ortho_tif_path}",
                    language="text",
                )


if __name__ == "__main__":
    main()
