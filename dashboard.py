#!/usr/bin/env python3

"""Streamlit dashboard for Urban3D-DeepRecon building extraction.

Workflow:
1. Enter a NYC address
2. Fetch matching NYS LiDAR + 2024 orthophoto tiles
3. Run SAM2 or U-Net segmentation
4. Post-process with geometry + LiDAR height filters
5. Export building footprints as GeoJSON

Run:  streamlit run dashboard.py
"""

import os
import zipfile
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

from src.nysgis_api import NYSGISAPI
from src.segmentation import (
    smp_inference_segmentation,
    sam2_inference_segmentation,
    unet_patch_inference_segmentation,
)
from src.jp2_to_tif import convert_jp2_to_tif
from src.postprocess import postprocess_mask, las_to_dsm
from src.reconstruction import run_reconstruction


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def _load_point_cloud_preview(lidar_path: str, max_points: int, seed: int = 0) -> Optional[pd.DataFrame]:
    """Load and subsample LiDAR points for fast in-app visualization.

    Returns a DataFrame with columns x,y,z,r,g,b in a local (meter) coordinate
    frame (centered around the tile). This avoids lat/lon map assumptions.
    """
    try:
        import laspy

        las = laspy.read(lidar_path)
        x = np.asarray(las.x)
        y = np.asarray(las.y)
        z = np.asarray(las.z)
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


def _build_textured_terrain_preview(
    *,
    ortho_tif_path: str,
    lidar_path: str,
    target_grid: int = 256,
    z_exaggeration: float = 1.0,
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
    """Download a URL to dest_path using Streamlit's built-in progress display."""
    import requests

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        bytes_downloaded = 0
        chunk_size = 8192
        progress_bar = st.progress(0.0) if total else None

        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                bytes_downloaded += len(chunk)
                if progress_bar and total:
                    progress_bar.progress(min(bytes_downloaded / total, 1.0))


def prepare_tile_for_address(address: str) -> Tuple[str, str, str]:
    """Resolve address -> tile, download LAS + ortho ZIP, and extract GeoTIFF.

    Returns:
        (tile_id, lidar_path, ortho_tif_path)
    """
    api = NYSGISAPI()

    st.write("Geocoding address and resolving NYS tile...")
    lidar_tile, ortho_zip_url = api.get_assets_for_address(address)
    tile_id = lidar_tile.tile_id

    st.write(f"Resolved tile ID: **{tile_id}**")

    # Prepare paths
    os.makedirs(DATA_DIR, exist_ok=True)
    lidar_path = os.path.join(DATA_DIR, f"{tile_id}.las")
    ortho_zip_path = os.path.join(DATA_DIR, f"{tile_id}.zip")

    # Download LAS
    st.write("Downloading LiDAR LAS tile...")
    if not os.path.exists(lidar_path):
        download_file(lidar_tile.direct_url, lidar_path)
    else:
        st.info(f"Using cached LiDAR: {lidar_path}")

    # Download ortho ZIP
    st.write("Downloading ortho ZIP tile...")
    if not os.path.exists(ortho_zip_path):
        download_file(ortho_zip_url, ortho_zip_path)
    else:
        st.info(f"Using cached ortho ZIP: {ortho_zip_path}")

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
                for m in sidecar_members:
                    zf.extract(m, DATA_DIR)

                # Convert JP2 -> GeoTIFF using existing helper
                convert_jp2_to_tif(jp2_path, ortho_tif_path)

    return tile_id, lidar_path, ortho_tif_path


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
    )


def _check_cached_segmentation(tile_id: str, method: str, key_hash: str) -> Optional[str]:
    """Check if segmentation already exists on disk (persists across app restarts)."""
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_{method}_{key_hash}_segmentation.png")
    if os.path.exists(seg_output_path):
        return seg_output_path
    return None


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
) -> str:
    """Run the selected segmentation model and cache outputs per tile/model.
    
    Checks disk cache first (persists across app restarts), then session cache.
    """
    key = _cache_key(
        tile_id,
        method,
        patch_size=patch_size,
        stride=stride,
        sam2_cfg=sam2_cfg,
        sam2_checkpoint=sam2_checkpoint,
        sam2_points_per_side=sam2_points_per_side,
        sam2_pred_iou_thresh=sam2_pred_iou_thresh,
        sam2_stability_score_thresh=sam2_stability_score_thresh,
        sam2_min_mask_region_area=sam2_min_mask_region_area,
        sam2_multimask_output=sam2_multimask_output,
    )

    key_bytes = str(key).encode("utf-8")
    key_hash = hashlib.sha1(key_bytes).hexdigest()[:10]
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_{method}_{key_hash}_segmentation.png")

    # Check disk cache first (survives app restart)
    disk_cached = _check_cached_segmentation(tile_id, method, key_hash)
    if disk_cached:
        st.info(f"✓ Using cached segmentation: {key_hash}")
        return disk_cached

    # Check session cache (faster, but lost on rerun)
    cache = st.session_state.setdefault("seg_cache", {})
    cached_path = cache.get(key)
    if cached_path and os.path.exists(cached_path):
        st.info(f"✓ Using session-cached segmentation: {key_hash}")
        return cached_path

    # Compute segmentation (expensive!)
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
        )
    else:
        raise ValueError(f"Unknown segmentation method: {method}")

    cache[key] = seg_output_path
    return seg_output_path


def load_ortho_as_image(tif_path: str) -> Image.Image:
    """Load a GeoTIFF as an RGB PIL image for display."""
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
    return Image.fromarray(rgb)


def main() -> None:
    st.title("Urban3D-DeepRecon – NYS Address Dashboard")
    st.markdown(
        """Enter a NYC address to fetch the corresponding NYS LiDAR
        and 2024 ortho tile, then run segmentation to extract
        building footprints.
        """
    )

    # Sidebar: run label, address, and model configuration
    st.sidebar.title("Run Configuration")
    run_name = st.sidebar.text_input("Run name", value="NYS Urban Tile Demo")
    default_address = "100 E 21st St, Brooklyn, NY 11226"
    address = st.sidebar.text_input("NYC address", value=default_address)

    # Adjacent tiles section
    with st.sidebar.expander("🗺️ Adjacent Tiles"):
        st.caption("Fetch neighboring tiles for larger area coverage")
        fetch_adjacent = st.checkbox("Enable adjacent tile fetching", value=False)
        adjacent_directions = st.multiselect(
            "Directions",
            options=["N", "S", "E", "W", "NE", "NW", "SE", "SW"],
            default=["N", "E"],
            disabled=not fetch_adjacent,
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Model selection")
    method = st.sidebar.selectbox(
        "Segmentation model",
        ["unet", "smp", "sam2"],
        format_func=lambda x: {
            "unet": "U-Net (custom)",
            "smp": "U-Net (SMP, ResNet34)",
            "sam2": "SAM v2.1",
        }[x],
        index=2,
    )

    patch_size = st.sidebar.number_input("Patch size (unet/smp)", min_value=64, max_value=1024, value=512, step=64)
    stride = st.sidebar.number_input("Stride (unet/smp)", min_value=32, max_value=1024, value=256, step=32)

    with st.sidebar.expander("Advanced (SAM2)"):
        sam2_cfg = st.text_input("SAM2 config", value="configs/sam2.1/sam2.1_hiera_s.yaml")
        sam2_checkpoint = st.text_input("SAM2 checkpoint", value="sam2.1_hiera_small.pt")
        sam2_points_per_side = st.number_input("Points per side", min_value=4, max_value=256, value=64, step=4)
        sam2_pred_iou_thresh = st.number_input("Pred IoU threshold", min_value=0.4, max_value=0.9, value=0.6, step=0.01, format="%.2f")
        sam2_stability_score_thresh = st.number_input("Stability score threshold", min_value=0.7, max_value=0.95, value=0.86, step=0.01, format="%.2f")
        sam2_min_mask_region_area = st.number_input("Min mask region area (px)", min_value=0, max_value=50000, value=80, step=10)
        sam2_multimask_output = st.checkbox("Multi-mask output", value=True)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Post-processing")
    enable_postproc = st.sidebar.checkbox("Enable building post-processing", value=True)

    with st.sidebar.expander("Geometry filters", expanded=True):
        postproc_min_area = st.number_input("Min area (m²)", min_value=0.0, max_value=10000.0, value=10.0, step=2.0, format="%.1f", help="Filter small regions")
        postproc_min_rect = st.number_input("Min rectangularity", min_value=0.0, max_value=1.0, value=0.20, step=0.01, format="%.2f", help="0=any shape, 1=perfect rectangle")
        morph_kernel = st.selectbox("Morphology kernel (px)", options=[3, 5, 7], index=0, help="Closing/opening kernel size")

    with st.sidebar.expander("LiDAR height filters"):
        enable_lidar_filter = st.checkbox("Enable LiDAR filtering", value=False, help="Can remove valid buildings if DSM is noisy")
        lidar_min_height = st.number_input("Min median height (m)", min_value=0.0, max_value=50.0, value=2.0, step=0.1, format="%.1f")
        lidar_max_std = st.number_input("Max height std (m)", min_value=0.0, max_value=50.0, value=8.0, step=0.5, format="%.1f")
        lidar_min_valid = st.number_input("Min fraction valid", min_value=0.0, max_value=1.0, value=0.3, step=0.05, format="%.2f")

    st.sidebar.markdown("---")
    col_btn1, col_btn2 = st.sidebar.columns(2)
    with col_btn1:
        run_clicked = st.button("🚀 Run Segmentation")
    with col_btn2:
        rerun_postproc = st.button("🔄 Re-run Post-proc", help="Re-run post-processing with updated filters (no new segmentation)")

    st.sidebar.markdown("---")
    st.sidebar.subheader("3D Reconstruction")
    enable_recon = st.sidebar.checkbox("Enable 3D reconstruction", value=False)

    with st.sidebar.expander("Preview (Point Cloud)"):
        enable_pc_preview = st.checkbox("Show LiDAR point cloud preview", value=True, disabled=not enable_recon)
        pc_max_points = st.number_input(
            "Max points",
            min_value=10000,
            max_value=300000,
            value=80000,
            step=10000,
            disabled=not enable_recon,
            help="Higher = denser but slower to render",
        )

    with st.sidebar.expander("Preview (Textured Terrain)"):
        enable_terrain_preview = st.checkbox(
            "Show textured terrain (LiDAR surface + orthophoto)",
            value=True,
            disabled=not enable_recon,
        )
        terrain_grid = st.number_input(
            "Target grid size",
            min_value=64,
            max_value=512,
            value=256,
            step=32,
            disabled=not enable_recon,
            help="Higher = sharper texture but slower",
        )
        terrain_z_exag = st.number_input(
            "Vertical exaggeration",
            min_value=0.1,
            max_value=10.0,
            value=1.5,
            step=0.1,
            disabled=not enable_recon,
        )
        terrain_show_seg = st.checkbox(
            "Overlay segmentation mask",
            value=False,
            disabled=not enable_recon,
            help="Highlight detected buildings on terrain",
        )
        terrain_seg_alpha = st.slider(
            "Overlay opacity",
            min_value=0.1,
            max_value=0.8,
            value=0.4,
            step=0.05,
            disabled=not enable_recon or not terrain_show_seg,
        )
        terrain_fetch_osm = st.checkbox(
            "Fetch OSM buildings (comparison)",
            value=False,
            disabled=not enable_recon,
            help="Download OpenStreetMap building footprints",
        )
    recon_method = st.sidebar.selectbox(
        "Meshing method",
        ["poisson", "bpa"],
        format_func=lambda x: {"poisson": "Poisson", "bpa": "Ball Pivoting (BPA)"}[x],
        disabled=not enable_recon,
    )
    recon_preset = st.sidebar.selectbox(
        "Quality preset",
        ["fast", "balanced", "high", "gpu_optimized"],
        format_func=lambda x: {
            "fast": "⚡ Fast (preview)",
            "balanced": "⚖️ Balanced",
            "high": "🎯 High quality",
            "gpu_optimized": "🚀 GPU Optimized (RTX)"
        }[x],
        disabled=not enable_recon,
        help="GPU Optimized uses larger batches and higher depth for RTX 3080+",
    )
    with st.sidebar.expander("Advanced (Reconstruction)"):
        recon_depth = st.number_input("Poisson depth", min_value=6, max_value=13, value=9, step=1, disabled=not enable_recon)
        recon_voxel = st.number_input("Voxel size (m)", min_value=0.01, max_value=5.0, value=0.25, step=0.05, disabled=not enable_recon)
        recon_nb = st.number_input("Outlier neighbors", min_value=5, max_value=100, value=20, step=1, disabled=not enable_recon)
        recon_std = st.number_input("Outlier std ratio", min_value=0.5, max_value=10.0, value=2.0, step=0.5, disabled=not enable_recon)
        recon_density_keep = st.number_input("Poisson density keep percentile", min_value=0.0, max_value=50.0, value=10.0, step=1.0, disabled=not enable_recon)
        recon_bpa_mult = st.number_input("BPA radii multiplier", min_value=1.0, max_value=10.0, value=3.0, step=0.5, disabled=not enable_recon)

    run_recon_clicked = st.sidebar.button(
        "🧱 Run Reconstruction",
        disabled=not enable_recon,
        help="Runs meshing on the cached LiDAR tile (no segmentation needed)",
    )

    # Initialize session state for caching segmentation results
    if "cached_seg" not in st.session_state:
        st.session_state.cached_seg = None  # {tile_id, seg_path, seg_mask, ortho_tif_path, lidar_path, pixel_size_m, dsm_transform}

    # Run segmentation (downloads data + runs model)
    if run_clicked:
        try:
            with st.spinner("Resolving tile and downloading data..."):
                tile_id, lidar_path, ortho_tif_path = prepare_tile_for_address(address)

            st.success(f"Data ready for tile {tile_id}.")

            # Show adjacent tiles if enabled
            if fetch_adjacent and adjacent_directions:
                api = NYSGISAPI()
                adj_tiles = api.get_adjacent_tiles(tile_id, adjacent_directions)
                available = {d: t for d, t in adj_tiles.items() if t}
                if available:
                    st.info(f"Adjacent tiles: {', '.join(f'{d}→{t}' for d, t in available.items())}")
                    # Store for later use
                    st.session_state["adjacent_tiles"] = available

            with st.spinner(f"Running segmentation ({method})..."):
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
                )

            # Load and cache segmentation
            seg_img = Image.open(seg_path)
            seg_mask = np.array(seg_img.convert("L")) > 127
            
            with rasterio.open(ortho_tif_path) as src:
                dsm_transform = src.transform
                pixel_size_m = src.res[0]
            
            st.session_state.cached_seg = {
                "tile_id": tile_id,
                "seg_path": seg_path,
                "seg_mask": seg_mask,
                "ortho_tif_path": ortho_tif_path,
                "lidar_path": lidar_path,
                "pixel_size_m": pixel_size_m,
                "dsm_transform": dsm_transform,
                "method": method,
            }
            # Invalidate post-processing cache when the underlying segmentation changes
            st.session_state.pop("cached_postproc", None)
            st.session_state.pop("cached_postproc_key", None)
            st.success(f"Segmentation complete with {method}.")
        except Exception as exc:
            st.error(f"Error during segmentation: {exc}")

    # Display results if we have cached segmentation
    cached = st.session_state.cached_seg
    if cached is not None:
        tile_id = cached["tile_id"]
        seg_path = cached["seg_path"]
        seg_mask = cached["seg_mask"]
        ortho_tif_path = cached["ortho_tif_path"]
        lidar_path = cached["lidar_path"]
        pixel_size_m = cached["pixel_size_m"]
        dsm_transform = cached["dsm_transform"]
        seg_method = cached["method"]
        
        seg_img = Image.open(seg_path)
        ortho_img = load_ortho_as_image(ortho_tif_path)

        # Post-processing (runs on button click or if enabled and segmentation just ran)
        postproc_mask: Optional[np.ndarray] = None
        qa_stats: dict = {}
        geojson_path: Optional[str] = None

        # Build postproc key to detect if filter settings have changed
        postproc_key = (
            tile_id,
            float(postproc_min_area),
            float(postproc_min_rect),
            int(morph_kernel),
            enable_lidar_filter,
            float(lidar_min_height) if enable_lidar_filter else 0.0,
            float(lidar_max_std) if enable_lidar_filter else 0.0,
            float(lidar_min_valid) if enable_lidar_filter else 0.0,
        )

        # Check if we already computed post-proc with these exact params
        cached_postproc_key = st.session_state.get("cached_postproc_key")
        postproc_needs_recompute = (cached_postproc_key != postproc_key)

        should_run_postproc = enable_postproc and (run_clicked or rerun_postproc or postproc_needs_recompute)
        
        if should_run_postproc:
            with st.spinner("Running post-processing pipeline..."):
                # Build DSM from LiDAR if enabled
                dsm: Optional[np.ndarray] = None
                if enable_lidar_filter and lidar_path and os.path.exists(lidar_path):
                    try:
                        with rasterio.open(ortho_tif_path) as src:
                            dsm_shape = (src.height, src.width)
                        dsm = las_to_dsm(lidar_path, dsm_shape, dsm_transform)
                    except Exception as e:
                        st.warning(f"Could not build DSM: {e}")

                # Run post-processing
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

                    # Export GeoJSON
                    geojson_path = seg_path.replace(".png", "_buildings.geojson")
                    with rasterio.open(ortho_tif_path) as src:
                        from src.postprocess import mask_to_polygons, clean_polygons, export_geojson
                        polys = mask_to_polygons(postproc_mask, src.transform)
                        polys = clean_polygons(polys, postproc_min_area, pixel_size_m * 0.5)
                        export_geojson(polys, geojson_path, src.crs)
                    
                    # Cache post-proc results
                    st.session_state.cached_postproc = {
                        "postproc_mask": postproc_mask,
                        "qa_stats": qa_stats,
                        "geojson_path": geojson_path,
                    }
                    st.session_state.cached_postproc_key = postproc_key
                    st.success("✓ Post-processing updated (cached)")
                except Exception as e:
                    st.warning(f"Post-processing error: {e}")
                    postproc_mask = None
        elif "cached_postproc" in st.session_state:
            # Use cached post-proc results
            pp = st.session_state.cached_postproc
            postproc_mask = pp.get("postproc_mask")
            qa_stats = pp.get("qa_stats", {})
            geojson_path = pp.get("geojson_path")

        # Point cloud preview (subsampled) - independent of meshing
        pc_df = None
        if enable_recon and enable_pc_preview and lidar_path and os.path.exists(lidar_path):
            if "pc_preview_cache" not in st.session_state:
                st.session_state.pc_preview_cache = {}
            pc_key = (tile_id, int(pc_max_points))
            pc_df = st.session_state.pc_preview_cache.get(pc_key)
            if pc_df is None:
                with st.spinner("Preparing LiDAR preview..."):
                    pc_df = _load_point_cloud_preview(lidar_path, int(pc_max_points), seed=0)
                if pc_df is not None:
                    st.session_state.pc_preview_cache[pc_key] = pc_df

        # Textured terrain preview (DSM surface + orthophoto colors)
        terrain_mesh = None
        if enable_recon and enable_terrain_preview and ortho_tif_path and lidar_path:
            if "terrain_preview_cache" not in st.session_state:
                st.session_state.terrain_preview_cache = {}
            # Cache version 2: includes flat_rgb for GLB export
            terrain_key = (tile_id, int(terrain_grid), float(terrain_z_exag), "v2")
            terrain_mesh = st.session_state.terrain_preview_cache.get(terrain_key)
            if terrain_mesh is None:
                with st.spinner("Building textured terrain preview..."):
                    terrain_mesh = _build_textured_terrain_preview(
                        ortho_tif_path=ortho_tif_path,
                        lidar_path=lidar_path,
                        target_grid=int(terrain_grid),
                        z_exaggeration=float(terrain_z_exag),
                    )
                if terrain_mesh is not None:
                    st.session_state.terrain_preview_cache[terrain_key] = terrain_mesh

        # OSM buildings fetch (for comparison)
        osm_buildings = None
        if enable_recon and terrain_fetch_osm and ortho_tif_path:
            if "osm_cache" not in st.session_state:
                st.session_state.osm_cache = {}
            osm_key = tile_id
            osm_buildings = st.session_state.osm_cache.get(osm_key)
            if osm_buildings is None:
                with st.spinner("Fetching OSM building footprints..."):
                    try:
                        with rasterio.open(ortho_tif_path) as src:
                            from pyproj import Transformer
                            # Get bounds in WGS84
                            bounds = src.bounds
                            crs_src = src.crs
                            transformer = Transformer.from_crs(crs_src, "EPSG:4326", always_xy=True)
                            min_lon, min_lat = transformer.transform(bounds.left, bounds.bottom)
                            max_lon, max_lat = transformer.transform(bounds.right, bounds.top)
                        osm_buildings = _fetch_osm_buildings((min_lon, min_lat, max_lon, max_lat))
                        st.session_state.osm_cache[osm_key] = osm_buildings
                        if osm_buildings:
                            st.success(f"Fetched {len(osm_buildings)} OSM buildings")
                        else:
                            st.info("No OSM buildings found in this area")
                    except Exception as e:
                        st.warning(f"Could not fetch OSM data: {e}")
                        osm_buildings = None

        # Reconstruction (separate from segmentation + post-proc)
        recon_stats = None
        recon_mesh_path = None
        if "recon_cache" not in st.session_state:
            st.session_state.recon_cache = {}

        def _recon_params_for_preset(preset: str) -> dict:
            preset = (preset or "balanced").lower()
            if preset == "fast":
                return {"voxel": 0.50, "depth": 8, "nb_neighbors": 15, "std_ratio": 2.5}
            if preset == "high":
                return {"voxel": 0.15, "depth": 10, "nb_neighbors": 25, "std_ratio": 1.8}
            if preset == "gpu_optimized":
                # Optimized for RTX 3080+ with 10GB+ VRAM
                return {"voxel": 0.20, "depth": 11, "nb_neighbors": 30, "std_ratio": 1.5}
            return {"voxel": 0.25, "depth": 9, "nb_neighbors": 20, "std_ratio": 2.0}

        preset_params = _recon_params_for_preset(recon_preset)
        effective_voxel = float(recon_voxel) if enable_recon else float(preset_params["voxel"])
        effective_depth = int(recon_depth) if enable_recon else int(preset_params["depth"])
        effective_nb = int(recon_nb)
        effective_std = float(recon_std)
        if enable_recon:
            # If user leaves advanced defaults unchanged, still apply preset to speed things up
            if float(recon_voxel) == 0.25 and recon_preset in {"fast", "high", "gpu_optimized"}:
                effective_voxel = float(preset_params["voxel"])
            if int(recon_depth) == 9 and recon_preset in {"fast", "high", "gpu_optimized"}:
                effective_depth = int(preset_params["depth"])
            if int(recon_nb) == 20 and recon_preset in {"fast", "high", "gpu_optimized"}:
                effective_nb = int(preset_params.get("nb_neighbors", 20))
            if float(recon_std) == 2.0 and recon_preset in {"fast", "high", "gpu_optimized"}:
                effective_std = float(preset_params.get("std_ratio", 2.0))

        recon_key = (
            tile_id,
            recon_method,
            recon_preset,
            float(effective_voxel),
            int(effective_depth),
            int(effective_nb),
            float(effective_std),
            float(recon_density_keep),
            float(recon_bpa_mult),
        )
        recon_hash = hashlib.sha1(str(recon_key).encode("utf-8")).hexdigest()[:10]
        recon_out_path = os.path.join(DATA_DIR, f"{tile_id}_{recon_method}_{recon_hash}_mesh.ply")

        cached_recon = st.session_state.recon_cache.get(recon_key)
        if cached_recon and os.path.exists(cached_recon.get("output_path", "")):
            recon_stats = cached_recon
            recon_mesh_path = cached_recon.get("output_path")

        if enable_recon and run_recon_clicked:
            if not (lidar_path and os.path.exists(lidar_path)):
                st.error("LiDAR file is missing; fetch a tile first.")
            else:
                prog = st.progress(0.0)
                status = st.empty()

                def _cb(step: str, p: float) -> None:
                    status.write(f"Reconstruction: {step}...")
                    prog.progress(min(max(float(p), 0.0), 1.0))

                with st.spinner("Running 3D reconstruction..."):
                    recon_stats = run_reconstruction(
                        lidar_path=lidar_path,
                        output_path=recon_out_path,
                        method=recon_method,
                        depth=int(effective_depth),
                        voxel_size=float(effective_voxel),
                        nb_neighbors=int(effective_nb),
                        std_ratio=float(effective_std),
                        density_keep_percentile=float(recon_density_keep),
                        bpa_radii_multiplier=float(recon_bpa_mult),
                        progress_cb=_cb,
                    )
                if recon_stats is not None and os.path.exists(recon_out_path):
                    st.session_state.recon_cache[recon_key] = recon_stats
                    recon_mesh_path = recon_out_path
                    status.write("Reconstruction: done")
                    prog.progress(1.0)
                else:
                    st.warning("Reconstruction failed; see logs for details.")

        # Tabbed display
        tab_seg, tab_postproc, tab_qa = st.tabs(["Segmentation", "Post-processed", "QA"])

        with tab_seg:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Orthophoto (NYS 2024)")
                st.image(ortho_img, width="stretch")

            with col2:
                st.subheader(f"Raw Segmentation ({seg_method.upper()})")
                st.image(seg_img, width="stretch")

        with tab_postproc:
            if postproc_mask is not None:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Orthophoto")
                    st.image(ortho_img, width="stretch")

                with col2:
                    st.subheader("Cleaned Building Footprints")
                    postproc_vis = Image.fromarray((postproc_mask.astype(np.uint8) * 255))
                    st.image(postproc_vis, width="stretch")

                # Show export paths
                if geojson_path and os.path.exists(geojson_path):
                    st.success(f"GeoJSON exported: {geojson_path}")
                    st.download_button(
                        "Download GeoJSON",
                        data=open(geojson_path, "r").read(),
                        file_name=os.path.basename(geojson_path),
                        mime="application/geo+json",
                    )
            else:
                st.info("Click '🔄 Re-run Post-proc' to process the segmentation mask.")

        with tab_qa:
            if qa_stats:
                st.subheader("Post-processing Statistics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Input Regions", qa_stats.get("input_regions", "N/A"))
                with col2:
                    st.metric("After Geometry Filter", qa_stats.get("after_geometry_filter", "N/A"))
                with col3:
                    st.metric("Final Regions", qa_stats.get("final_regions", "N/A"))

                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Removed by Area", qa_stats.get("removed_by_area", "N/A"))
                    st.metric("Removed by Rectangularity", qa_stats.get("removed_by_rectangularity", "N/A"))
                with col2:
                    st.metric("Removed by LiDAR Height", qa_stats.get("removed_by_lidar_height", "N/A"))
                    st.metric("Removed by LiDAR Std", qa_stats.get("removed_by_lidar_std", "N/A"))

                # Coverage stats
                st.markdown("---")
                st.subheader("Coverage Analysis")
                if postproc_mask is not None:
                    total_px = postproc_mask.size
                    building_px = int(postproc_mask.sum())
                    non_building_px = total_px - building_px
                    building_pct = 100.0 * building_px / total_px
                    non_building_pct = 100.0 - building_pct
                    building_area_m2 = building_px * (pixel_size_m ** 2)
                    non_building_area_m2 = non_building_px * (pixel_size_m ** 2)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Building Coverage", f"{building_pct:.1f}%")
                        st.metric("Building Area", f"{building_area_m2:,.0f} m²")
                    with col2:
                        st.metric("Non-Building Coverage", f"{non_building_pct:.1f}%")
                        st.metric("Non-Building Area", f"{non_building_area_m2:,.0f} m²")

                # Terrain elevation stats (if terrain preview is available)
                if terrain_mesh is not None:
                    st.markdown("---")
                    st.subheader("Terrain Elevation")
                    z_arr = np.asarray(terrain_mesh["z"])
                    dsm_base = terrain_mesh.get("dsm_base", 0)
                    z_actual = z_arr / float(terrain_z_exag) + float(dsm_base)
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Min Elevation", f"{z_actual.min():.1f} m")
                    with col2:
                        st.metric("Max Elevation", f"{z_actual.max():.1f} m")
                    with col3:
                        st.metric("Mean Elevation", f"{np.mean(z_actual):.1f} m")
                    with col4:
                        st.metric("Elevation Range", f"{z_actual.max() - z_actual.min():.1f} m")
            else:
                st.info("Click '🔄 Re-run Post-proc' to see QA statistics.")

        # Tile metadata (always shown if we have cached data)
        st.markdown("---")
        st.markdown("**Tile metadata**")
        st.code(
            f"Tile ID: {tile_id}\n"
            f"LiDAR LAS: {lidar_path}\n"
            f"Ortho TIF: {ortho_tif_path}",
            language="text",
        )

        if enable_recon and enable_pc_preview:
            st.markdown("---")
            st.markdown("**LiDAR Point Cloud Preview**")
            if pc_df is None:
                st.info("Point cloud preview unavailable (missing LiDAR or failed to load).")
            else:
                # Create 3D scatter using Plotly (more reliable than PyDeck PointCloudLayer)
                fig = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=pc_df["x"],
                            y=pc_df["y"],
                            z=pc_df["z"],
                            mode="markers",
                            marker=dict(
                                size=1.5,
                                color=pc_df["z"],  # Color by height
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
                    title="Subsampled LiDAR Point Cloud (height-colored)",
                    scene=dict(
                        xaxis_title="X (m)",
                        yaxis_title="Y (m)",
                        zaxis_title="Z (m)",
                        aspectmode="data",
                        camera=dict(
                            eye=dict(x=1.5, y=1.5, z=1.2)
                        ),
                    ),
                    width=None,
                    height=600,
                    showlegend=False,
                )
                st.plotly_chart(fig, width="stretch")

        if enable_recon and enable_terrain_preview:
            st.markdown("---")
            st.markdown("**Walkable Platform (Textured Terrain Preview)**")
            if terrain_mesh is None:
                st.info("Terrain preview unavailable (missing ortho/LiDAR or failed to build).")
            else:
                # Determine vertex colors (with optional segmentation overlay)
                if terrain_show_seg and postproc_mask is not None:
                    vertex_colors = _blend_segmentation_overlay(
                        terrain_mesh["flat_rgb"],
                        postproc_mask,
                        terrain_mesh["grid_shape"],
                        alpha=float(terrain_seg_alpha),
                        color=(255, 80, 80),  # red tint for buildings
                    )
                else:
                    vertex_colors = terrain_mesh["vertexcolor"]

                fig = go.Figure(
                    data=[
                        go.Mesh3d(
                            x=terrain_mesh["x"],
                            y=terrain_mesh["y"],
                            z=terrain_mesh["z"],
                            i=terrain_mesh["i"],
                            j=terrain_mesh["j"],
                            k=terrain_mesh["k"],
                            vertexcolor=vertex_colors,
                            flatshading=False,  # smoother shading
                            lighting=dict(
                                ambient=0.4,
                                diffuse=0.6,
                                specular=0.1,
                                roughness=0.8,
                                fresnel=0.1,
                            ),
                            lightposition=dict(x=1000, y=1000, z=2000),
                            name="Terrain",
                        )
                    ]
                )
                fig.update_layout(
                    title="LiDAR DSM surface colored by orthophoto" + (" + segmentation" if terrain_show_seg and postproc_mask is not None else ""),
                    scene=dict(
                        xaxis_title="X (m)",
                        yaxis_title="Y (m)",
                        zaxis_title="Z (m)",
                        aspectmode="data",
                        camera=dict(eye=dict(x=1.6, y=1.6, z=0.8)),
                    ),
                    width=None,
                    height=650,
                    showlegend=False,
                    margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(fig, width="stretch")

                # Export buttons
                col_glb, col_csv, col_info = st.columns([1, 1, 1])
                with col_glb:
                    glb_bytes = _export_terrain_glb(terrain_mesh)
                    st.download_button(
                        "📦 Download GLB",
                        data=glb_bytes,
                        file_name=f"{tile_id}_terrain.glb",
                        mime="model/gltf-binary",
                    )
                with col_csv:
                    # Export measurement data as CSV
                    h, w = terrain_mesh["grid_shape"]
                    z_data = terrain_mesh.get("z_raw", terrain_mesh["z"].reshape(h, w) if hasattr(terrain_mesh["z"], "reshape") else None)
                    if z_data is not None:
                        z_arr = np.asarray(z_data) if not isinstance(z_data, np.ndarray) else z_data
                        z_flat = z_arr.ravel() if z_arr.ndim > 1 else z_arr
                        dsm_base = terrain_mesh.get("dsm_base", 0)
                        z_actual = z_flat / float(terrain_z_exag) + float(dsm_base)
                        meas_df = pd.DataFrame({
                            "x_m": terrain_mesh["x"],
                            "y_m": terrain_mesh["y"],
                            "z_m": z_flat,
                            "elevation_m": z_actual,
                        })
                        csv_bytes = meas_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "📊 Download CSV",
                            data=csv_bytes,
                            file_name=f"{tile_id}_measurements.csv",
                            mime="text/csv",
                        )
                with col_info:
                    h, w = terrain_mesh["grid_shape"]
                    z_arr = np.asarray(terrain_mesh["z"])
                    st.caption(f"Grid: {w}×{h} • Height range: {z_arr.min():.1f}–{z_arr.max():.1f}m")

            # OSM comparison metrics
            if osm_buildings:
                st.markdown("**OpenStreetMap Comparison**")
                osm_count = len(osm_buildings)
                detected_count = qa_stats.get("final_region_count", 0) if qa_stats else 0
                col_osm, col_det, col_ratio = st.columns(3)
                with col_osm:
                    st.metric("OSM buildings", osm_count)
                with col_det:
                    st.metric("Detected buildings", detected_count)
                with col_ratio:
                    ratio = detected_count / osm_count if osm_count > 0 else 0
                    st.metric("Detection ratio", f"{ratio:.1%}")
                st.caption("Note: OSM may include structures not visible from above; segmentation detects rooftops only.")

        if enable_recon:
            st.markdown("---")
            st.markdown("**3D Reconstruction**")
            if recon_mesh_path and os.path.exists(recon_mesh_path):
                if recon_stats:
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("Points (raw)", f"{recon_stats.get('n_points_raw', 0):,}")
                    with c2:
                        st.metric("Points (filtered)", f"{recon_stats.get('n_points_filtered', 0):,}")
                    with c3:
                        st.metric("Triangles", f"{recon_stats.get('n_triangles', 0):,}")
                    st.caption(f"Runtime: {recon_stats.get('duration_s', 0.0):.1f}s")

                st.success(f"Mesh saved: {recon_mesh_path}")
                with open(recon_mesh_path, "rb") as f:
                    st.download_button(
                        "Download mesh (PLY)",
                        data=f.read(),
                        file_name=os.path.basename(recon_mesh_path),
                        mime="application/octet-stream",
                    )
            else:
                st.info("Click '🧱 Run Reconstruction' in the sidebar to generate a mesh.")


if __name__ == "__main__":
    main()
