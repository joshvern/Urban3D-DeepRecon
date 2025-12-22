#!/usr/bin/env python3
"""
Precompute and cache featured NYC tiles so Streamlit can serve model comparisons
without running SAM2 in the cloud. For each address, this script:

1. Resolves the NYS tile via NYSGISAPI
2. Downloads LiDAR (.las) and ortho ZIP into data/ (with optional GCS cache)
3. Converts JP2 -> GeoTIFF if needed
4. Loads NYS baseline footprints and builds prompt boxes
5. Runs SAM2 with baseline prompting to create a segmentation mask
6. Uploads the segmentation mask to GCS cache (and reuses existing cache when present)

Requires the same environment as the dashboard (PyTorch + SAM2 dependencies).
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import zipfile
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import box

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PRECOMPUTED_ADDR_PATH_DEFAULT = os.path.join(DATA_DIR, "precomputed_addresses.json")

# Precompute settings are intentionally FIXED to avoid cache-key mismatches.
# Cloud Run is CPU-only and must be able to locate GPU-precomputed artifacts.
PRECOMPUTE_METHOD_FOR_CACHE = "sam2_prompt"
PRECOMPUTE_PATCH_SIZE = 512
PRECOMPUTE_STRIDE = 256
PRECOMPUTE_SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
PRECOMPUTE_SAM2_CHECKPOINT = "sam2.1_hiera_small.pt"
PRECOMPUTE_SAM2_POINTS_PER_SIDE = 64
PRECOMPUTE_SAM2_PRED_IOU_THRESH = 0.70
PRECOMPUTE_SAM2_STABILITY_SCORE_THRESH = 0.90
PRECOMPUTE_SAM2_MIN_MASK_REGION_AREA = 120
PRECOMPUTE_SAM2_MULTIMASK_OUTPUT = True
PRECOMPUTE_SAM2_TILE_SIZE = 2048
PRECOMPUTE_SAM2_OVERLAP = 64
PRECOMPUTE_SAM2_PROMPT_SCORE_THRESH = 0.35
PRECOMPUTE_SAM2_PROMPT_WITH_BASELINE = True

# Ensure project root is on sys.path so `import src.*` works when running from scripts/
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.jp2_to_tif import convert_jp2_to_tif
from src.nysgis_api import NYSGISAPI
from src.segmentation import sam2_inference_segmentation

# Optional remote cache configuration.
# Left empty by default to avoid leaking account-specific operational details.
GCS_BUCKET = os.environ.get("GCS_BUCKET", "").strip()
GCS_PREFIX = os.environ.get("GCS_PREFIX", "").strip()

NYC_COUNTY_FOOTPRINT_ZIPS: Dict[str, str] = {
    "Bronx": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Bronx_Building_Footprints.zip",
    "Kings": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Kings_Building_Footprints.zip",
    "New York": "https://gisdata.ny.gov/GISData/State/Building_Footprints/New_York_Building_Footprints.zip",
    "Queens": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Queens_Building_Footprints.zip",
    "Richmond": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Richmond_Building_Footprints.zip",
}


def _get_gcs_client():
    try:
        from google.cloud import storage  # type: ignore

        return storage.Client()
    except Exception:
        return None


def _gcs_blob(filename: str):
    if not GCS_BUCKET:
        return None
    client = _get_gcs_client()
    if not client:
        return None
    try:
        bucket = client.bucket(GCS_BUCKET)
        return bucket.blob(f"{GCS_PREFIX.rstrip('/')}/{filename}")
    except Exception:
        return None


def _list_gcs_cache_objects() -> set[str]:
    """Return basenames of objects under GCS_PREFIX in the configured bucket."""
    client = _get_gcs_client()
    if not client or not GCS_BUCKET:
        return set()
    try:
        bucket = client.bucket(GCS_BUCKET)
        prefix = f"{GCS_PREFIX.rstrip('/')}/"
        out: set[str] = set()
        for blob in bucket.list_blobs(prefix=prefix):
            name = getattr(blob, "name", "") or ""
            if not name.startswith(prefix):
                continue
            out.add(name[len(prefix) :])
        return out
    except Exception:
        return set()


def _load_grouped_addresses_json(path: str) -> dict[str, list[dict[str, str]]]:
    """Load {group: [{address,label?}, ...]} preserving order and optional labels."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: dict[str, list[dict[str, str]]] = {}
    if not isinstance(data, dict):
        return out
    for group, items in data.items():
        if not isinstance(items, list):
            continue
        entries: list[dict[str, str]] = []
        for item in items:
            if isinstance(item, dict):
                addr = item.get("address")
                label = item.get("label")
                if isinstance(addr, str) and addr.strip():
                    rec: dict[str, str] = {"address": addr.strip()}
                    if isinstance(label, str) and label.strip():
                        rec["label"] = label.strip()
                    entries.append(rec)
            elif isinstance(item, str) and item.strip():
                entries.append({"address": item.strip()})
        if entries:
            out[str(group)] = entries
    return out


def _write_grouped_addresses_json(path: str, grouped: dict[str, list[dict[str, str]]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(grouped, f, indent=2, sort_keys=True)
        f.write("\n")


def _expected_segmentation_key_hash(tile_id: str, args) -> str:
    method_for_cache = PRECOMPUTE_METHOD_FOR_CACHE
    key = _cache_key(
        tile_id,
        method_for_cache,
        patch_size=PRECOMPUTE_PATCH_SIZE,
        stride=PRECOMPUTE_STRIDE,
        sam2_cfg=PRECOMPUTE_SAM2_CFG,
        sam2_checkpoint=PRECOMPUTE_SAM2_CHECKPOINT,
        sam2_points_per_side=PRECOMPUTE_SAM2_POINTS_PER_SIDE,
        sam2_pred_iou_thresh=PRECOMPUTE_SAM2_PRED_IOU_THRESH,
        sam2_stability_score_thresh=PRECOMPUTE_SAM2_STABILITY_SCORE_THRESH,
        sam2_min_mask_region_area=PRECOMPUTE_SAM2_MIN_MASK_REGION_AREA,
        sam2_multimask_output=PRECOMPUTE_SAM2_MULTIMASK_OUTPUT,
        sam2_tile_size=PRECOMPUTE_SAM2_TILE_SIZE,
        sam2_overlap=PRECOMPUTE_SAM2_OVERLAP,
        sam2_prompt_score_thresh=PRECOMPUTE_SAM2_PROMPT_SCORE_THRESH,
        sam2_prompt_with_baseline=PRECOMPUTE_SAM2_PROMPT_WITH_BASELINE,
    )
    return hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:10]


def prune_addresses_json_missing_assets(*, json_path: str, api: NYSGISAPI, args) -> None:
    """Remove addresses from the grouped JSON that don't have LAS+ZIP+segmentation in GCS."""
    grouped = _load_grouped_addresses_json(json_path)
    if not grouped:
        print(f"No grouped addresses found at {json_path}; skipping prune")
        return

    objects = _list_gcs_cache_objects()
    if not objects:
        print("Warning: could not list GCS cache objects; skipping prune")
        return

    kept: dict[str, list[dict[str, str]]] = {}
    removed_count = 0
    checked_count = 0

    for group, entries in grouped.items():
        kept_entries: list[dict[str, str]] = []
        for entry in entries:
            address = (entry.get("address") or "").strip()
            if not address:
                continue
            checked_count += 1
            try:
                lidar_tile, _ortho_zip_url = api.get_assets_for_address(address)
                tile_id = lidar_tile.tile_id
            except Exception:
                removed_count += 1
                continue

            key_hash = _expected_segmentation_key_hash(tile_id, args)
            required = {
                f"{tile_id}.las.gz",
                f"{tile_id}.zip",
                f"{tile_id}_sam2_prompt_{key_hash}_segmentation.png",
            }
            if required.issubset(objects):
                kept_entries.append(entry)
            else:
                removed_count += 1

        if kept_entries:
            kept[group] = kept_entries

    if removed_count == 0:
        print(f"Prune check complete: {checked_count} addresses ok; no changes")
        return

    backup_path = json_path + ".bak"
    try:
        if os.path.exists(json_path):
            shutil.copy2(json_path, backup_path)
            print(f"Wrote backup: {backup_path}")
    except Exception:
        pass

    _write_grouped_addresses_json(json_path, kept)
    print(f"Pruned {removed_count} / {checked_count} addresses missing required cache assets")


def _safe_filename_from_url(url: str) -> str:
    return url.split("/")[-1]


def download_file(url: str, dest_path: str) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, dest_path)


def download_with_gcs_cache(url: str, dest_path: str) -> None:
    is_las = dest_path.lower().endswith(".las")
    blob_name = os.path.basename(dest_path) + (".gz" if is_las else "")
    blob = _gcs_blob(blob_name)

    # If the asset already exists locally, make sure it exists in GCS as well.
    # This prevents reruns from skipping uploads just because files are present on disk.
    if os.path.exists(dest_path):
        if blob and blob.exists():
            return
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
                print(f"Uploaded existing local file to GCS cache: gs://{blob.bucket.name}/{blob.name}")
            except Exception as e:
                print(f"Warning: failed to upload existing local file to GCS cache ({e})")
        return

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
            print(f"Using GCS cache: gs://{blob.bucket.name}/{blob.name}")
            return
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    download_file(url, dest_path)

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
            print(f"Uploaded to GCS cache: gs://{blob.bucket.name}/{blob.name}")
        except Exception as e:
            print(f"Warning: failed to upload to GCS cache ({e})")


def upload_segmentation_to_gcs(local_seg_path: str, tile_id: str, method: str, key_hash: str) -> bool:
    if not local_seg_path or not os.path.exists(local_seg_path):
        return False
    blob_name = f"{tile_id}_{method}_{key_hash}_segmentation.png"
    blob = _gcs_blob(blob_name)
    if not blob:
        return False
    try:
        blob.cache_control = "public, max-age=2592000"
        blob.upload_from_filename(local_seg_path, content_type="image/png")
        print(f"Uploaded segmentation to GCS: gs://{blob.bucket.name}/{blob.name}")
        return True
    except Exception as e:
        print(f"Warning: failed to upload segmentation to GCS ({e})")
        return False


def download_segmentation_from_gcs(tile_id: str, method: str, key_hash: str, dest_path: str) -> bool:
    blob_name = f"{tile_id}_{method}_{key_hash}_segmentation.png"
    blob = _gcs_blob(blob_name)
    if not blob or not blob.exists():
        return False
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        blob.download_to_filename(dest_path)
        print(f"Using cached segmentation from GCS: gs://{blob.bucket.name}/{blob.name}")
        return True
    except Exception as e:
        print(f"Warning: failed to download cached segmentation ({e})")
        return False


def _find_first_gdb_dir(root: str) -> Optional[str]:
    if not os.path.exists(root):
        return None
    for dirpath, dirnames, _filenames in os.walk(root):
        for dn in dirnames:
            if dn.lower().endswith(".gdb"):
                return os.path.join(dirpath, dn)
    return None


def _ensure_county_footprints_gdb(county: str) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    preferred = os.path.join(DATA_DIR, f"{county}_Building_Footprints", f"{county}_Building_Footprints.gdb")
    if os.path.exists(preferred):
        return preferred

    alt_root = os.path.join(DATA_DIR, f"{county}_Building_Footprints")
    alt_gdb = _find_first_gdb_dir(alt_root)
    if alt_gdb:
        return alt_gdb

    url = NYC_COUNTY_FOOTPRINT_ZIPS[county]
    dest_dir = os.path.join(DATA_DIR, f"{county}_Building_Footprints")
    os.makedirs(dest_dir, exist_ok=True)
    zip_name = _safe_filename_from_url(url)
    zip_path = os.path.join(dest_dir, zip_name)
    if not os.path.exists(zip_path):
        download_file(url.replace(" ", "%20"), zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    gdb_path = _find_first_gdb_dir(dest_dir)
    if not gdb_path:
        raise RuntimeError(f"Could not find .gdb after extracting: {zip_path}")
    return gdb_path


def _ensure_nyc_footprints_gdbs() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for county in ["Bronx", "Kings", "New York", "Queens", "Richmond"]:
        out[county] = _ensure_county_footprints_gdb(county)
    return out


def _load_nys_baseline_footprints_for_tile(
    *, ortho_tif_path: str, gdb_paths: Tuple[str, ...], gdb_mtimes: Tuple[float, ...]
) -> Dict:
    if not os.path.exists(ortho_tif_path):
        raise FileNotFoundError(ortho_tif_path)

    with rasterio.open(ortho_tif_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        crs = src.crs
        b = src.bounds

    tile_bounds_geom = box(float(b.left), float(b.bottom), float(b.right), float(b.top))

    all_parts: List[gpd.GeoDataFrame] = []
    for gdb_path in gdb_paths:
        if not os.path.exists(gdb_path):
            continue

        layer = _layer_name_from_gdb(gdb_path)
        info = pyogrio.read_info(gdb_path, layer=layer)
        src_crs = info.get("crs")
        if not src_crs:
            continue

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
            try:
                gdf = pyogrio.read_dataframe(gdb_path, layer=layer, bbox=(minx, miny, maxx, maxy))
            except Exception:
                continue

        if gdf is None or len(gdf) == 0:
            continue

        if gdf.crs is None:
            gdf = gdf.set_crs(src_crs)
        if str(gdf.crs) != str(crs):
            try:
                gdf = gdf.to_crs(crs)
            except Exception:
                continue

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

    gdf_all = gpd.GeoDataFrame(pd.concat(all_parts, ignore_index=True), geometry="geometry", crs=crs)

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
        mask = mask_u8 > 0

    return {"mask": mask, "gdf": gdf_all}


def _layer_name_from_gdb(gdb_path: str) -> str:
    layers = pyogrio.list_layers(gdb_path)
    if hasattr(layers, "shape") and layers.shape[0] >= 1:
        return str(layers[0][0])
    return os.path.splitext(os.path.basename(gdb_path))[0]


def _cache_key(tile_id: str, method: str, **kwargs) -> Tuple:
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


def _build_prompt_boxes(baseline_gdf: gpd.GeoDataFrame, transform: Affine, width: int, height: int) -> Optional[np.ndarray]:
    if baseline_gdf is None or len(baseline_gdf) == 0:
        return None
    inv = ~transform
    pixel_area_units = float(abs(transform.a * transform.e))
    boxes = []
    for geom in baseline_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        try:
            if pixel_area_units > 0:
                area_px = float(geom.area) / pixel_area_units
                if area_px < 120:
                    continue
        except Exception:
            pass
        minx, miny, maxx, maxy = geom.bounds
        c0, r0 = inv * (minx, maxy)
        c1, r1 = inv * (maxx, miny)
        x0 = int(np.floor(min(c0, c1)))
        y0 = int(np.floor(min(r0, r1)))
        x1 = int(np.ceil(max(c0, c1)))
        y1 = int(np.ceil(max(r0, r1)))
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(1, min(width, x1))
        y1 = max(1, min(height, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        boxes.append((x0, y0, x1, y1, float(getattr(geom, "area", 0.0))))

    if not boxes:
        return None
    boxes.sort(key=lambda t: t[4], reverse=True)
    boxes = boxes[:2000]
    return np.array([[b[0], b[1], b[2], b[3]] for b in boxes], dtype=np.float32)


def ensure_tile_assets(api: NYSGISAPI, address: str) -> Tuple[str, str, str]:
    tile = api.get_assets_for_address(address)
    lidar_tile = tile[0]
    ortho_zip_url = tile[1]
    tile_id = lidar_tile.tile_id

    os.makedirs(DATA_DIR, exist_ok=True)
    lidar_path = os.path.join(DATA_DIR, f"{tile_id}.las")
    ortho_zip_path = os.path.join(DATA_DIR, f"{tile_id}.zip")
    ortho_tif_path = os.path.join(DATA_DIR, f"{tile_id}.tif")

    if not os.path.exists(lidar_path):
        download_with_gcs_cache(lidar_tile.direct_url, lidar_path)
    if not os.path.exists(ortho_zip_path):
        download_with_gcs_cache(ortho_zip_url, ortho_zip_path)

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
                sidecar_members = [m for m in members for ext in sidecar_exts if m.lower().endswith(ext) and base_name in os.path.basename(m)]
                jp2_path = zf.extract(jp2_member, DATA_DIR)
                for m in sidecar_members:
                    zf.extract(m, DATA_DIR)
                convert_jp2_to_tif(jp2_path, ortho_tif_path)
    return tile_id, lidar_path, ortho_tif_path


def precompute_address(address: str, api: NYSGISAPI, gdb_paths: Tuple[str, ...], gdb_mtimes: Tuple[float, ...], args) -> None:
    print(f"\n=== {address} ===")
    tile_id, _lidar_path, ortho_tif_path = ensure_tile_assets(api, address)

    with rasterio.open(ortho_tif_path) as src:
        gdbs = gdb_paths
        baseline = _load_nys_baseline_footprints_for_tile(
            ortho_tif_path=ortho_tif_path, gdb_paths=gdbs, gdb_mtimes=gdb_mtimes
        )
        baseline_mask = baseline.get("mask")
        baseline_gdf = baseline.get("gdf")
        prompt_boxes = _build_prompt_boxes(baseline_gdf, src.transform, int(src.width), int(src.height))

    # Use fixed settings in cache key so Cloud Run can find these.
    method_for_cache = PRECOMPUTE_METHOD_FOR_CACHE
    key = _cache_key(
        tile_id,
        method_for_cache,
        patch_size=PRECOMPUTE_PATCH_SIZE,
        stride=PRECOMPUTE_STRIDE,
        sam2_cfg=PRECOMPUTE_SAM2_CFG,
        sam2_checkpoint=PRECOMPUTE_SAM2_CHECKPOINT,
        sam2_points_per_side=PRECOMPUTE_SAM2_POINTS_PER_SIDE,
        sam2_pred_iou_thresh=PRECOMPUTE_SAM2_PRED_IOU_THRESH,
        sam2_stability_score_thresh=PRECOMPUTE_SAM2_STABILITY_SCORE_THRESH,
        sam2_min_mask_region_area=PRECOMPUTE_SAM2_MIN_MASK_REGION_AREA,
        sam2_multimask_output=PRECOMPUTE_SAM2_MULTIMASK_OUTPUT,
        sam2_tile_size=PRECOMPUTE_SAM2_TILE_SIZE,
        sam2_overlap=PRECOMPUTE_SAM2_OVERLAP,
        sam2_prompt_score_thresh=PRECOMPUTE_SAM2_PROMPT_SCORE_THRESH,
        sam2_prompt_with_baseline=PRECOMPUTE_SAM2_PROMPT_WITH_BASELINE,
    )
    key_hash = hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:10]
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_{method_for_cache}_{key_hash}_segmentation.png")

    if download_segmentation_from_gcs(tile_id, method_for_cache, key_hash, seg_output_path):
        return
    if os.path.exists(seg_output_path):
        print(f"Using existing local segmentation: {seg_output_path}")
        upload_segmentation_to_gcs(seg_output_path, tile_id, method_for_cache, key_hash)
        return

    sam2_inference_segmentation(
        ortho_tif_path,
        seg_output_path,
        model_cfg=PRECOMPUTE_SAM2_CFG,
        checkpoint=PRECOMPUTE_SAM2_CHECKPOINT,
        points_per_side=PRECOMPUTE_SAM2_POINTS_PER_SIDE,
        pred_iou_thresh=PRECOMPUTE_SAM2_PRED_IOU_THRESH,
        stability_score_thresh=PRECOMPUTE_SAM2_STABILITY_SCORE_THRESH,
        min_mask_region_area=PRECOMPUTE_SAM2_MIN_MASK_REGION_AREA,
        multimask_output=PRECOMPUTE_SAM2_MULTIMASK_OUTPUT,
        prompt_baseline_mask=baseline_mask,
        prompt_boxes=prompt_boxes,
        prompt_score_thresh=PRECOMPUTE_SAM2_PROMPT_SCORE_THRESH,
    )

    upload_segmentation_to_gcs(seg_output_path, tile_id, method_for_cache, key_hash)


def load_addresses(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    addrs: List[str] = []
    if isinstance(data, dict):
        for _, items in data.items():
            if isinstance(items, list):
                for addr in items:
                    address_text = None
                    if isinstance(addr, dict):
                        if isinstance(addr.get("address"), str) and addr.get("address").strip():
                            address_text = addr.get("address").strip()
                    elif isinstance(addr, str) and addr.strip():
                        address_text = addr.strip()
                    if address_text:
                        addrs.append(address_text)
    return addrs


def main():
    parser = argparse.ArgumentParser(description="Precompute featured NYC tiles and upload caches")
    parser.add_argument("--addresses", default=PRECOMPUTED_ADDR_PATH_DEFAULT, help="Path to JSON of grouped addresses")
    # Backwards-compatible flags (ignored): precompute settings are fixed to keep
    # cache keys stable across environments.
    parser.add_argument("--sam2-cfg", dest="sam2_cfg", default=PRECOMPUTE_SAM2_CFG, help="(ignored; fixed for cache stability)")
    parser.add_argument("--sam2-checkpoint", dest="sam2_checkpoint", default=PRECOMPUTE_SAM2_CHECKPOINT, help="(ignored; fixed for cache stability)")
    parser.add_argument("--sam2-points-per-side", dest="sam2_points_per_side", type=int, default=PRECOMPUTE_SAM2_POINTS_PER_SIDE, help="(ignored; fixed for cache stability)")
    parser.add_argument("--sam2-pred-iou-thresh", dest="sam2_pred_iou_thresh", type=float, default=PRECOMPUTE_SAM2_PRED_IOU_THRESH, help="(ignored; fixed for cache stability)")
    parser.add_argument("--sam2-stability-score-thresh", dest="sam2_stability_score_thresh", type=float, default=PRECOMPUTE_SAM2_STABILITY_SCORE_THRESH, help="(ignored; fixed for cache stability)")
    parser.add_argument("--sam2-min-mask-region-area", dest="sam2_min_mask_region_area", type=int, default=PRECOMPUTE_SAM2_MIN_MASK_REGION_AREA, help="(ignored; fixed for cache stability)")
    parser.add_argument("--patch-size", type=int, default=PRECOMPUTE_PATCH_SIZE, help="(ignored; fixed for cache stability)")
    parser.add_argument("--stride", type=int, default=PRECOMPUTE_STRIDE, help="(ignored; fixed for cache stability)")
    args = parser.parse_args()

    addresses = load_addresses(args.addresses)
    if not addresses:
        raise SystemExit(f"No addresses found in {args.addresses}")

    print(f"Loaded {len(addresses)} addresses from {args.addresses}")

    api = NYSGISAPI()
    gdbs = _ensure_nyc_footprints_gdbs()
    gdb_paths = tuple(gdbs.values())
    gdb_mtimes = tuple((os.path.getmtime(p) if os.path.exists(p) else 0.0) for p in gdb_paths)

    for addr in addresses:
        try:
            precompute_address(addr, api, gdb_paths, gdb_mtimes, args)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"Error processing {addr}: {e}")

    # Clean up featured list: only keep addresses whose required cached artifacts exist in GCS.
    try:
        prune_addresses_json_missing_assets(json_path=args.addresses, api=api, args=args)
    except Exception as e:
        print(f"Warning: failed to prune addresses JSON ({e})")


if __name__ == "__main__":
    main()
