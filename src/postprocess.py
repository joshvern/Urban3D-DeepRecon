#!/usr/bin/env python
"""Building segmentation post-processing using geometry heuristics and LiDAR.

Pipeline:
1. Morphological cleanup (closing + opening)
2. Connected component labeling
3. Geometry filtering (area, rectangularity)
4. LiDAR height filtering (median height, variance)
5. Polygonization and GeoJSON export
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import rasterio.features
from rasterio.transform import Affine
from shapely.geometry import MultiPolygon, Polygon, shape
import geopandas as gpd

from skimage.measure import label, regionprops
from skimage.morphology import closing, opening

try:
    from skimage.morphology import footprint_rectangle
    def _square(size: int) -> np.ndarray:
        return footprint_rectangle((size, size))
except ImportError:
    from skimage.morphology import square as _square

try:
    import laspy
except ImportError:
    laspy = None


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def ensure_binary(mask: np.ndarray) -> np.ndarray:
    """Convert any mask to strict 0/1 uint8."""
    return (mask > 0).astype(np.uint8)


def morphology_clean(binary: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply closing then opening to fill gaps and remove spurs."""
    selem = _square(kernel_size) if kernel_size > 0 else _square(3)
    return opening(closing(binary, selem), selem).astype(np.uint8)


def label_regions(binary: np.ndarray) -> np.ndarray:
    """Return labeled connected-component array (8-connected)."""
    return label(binary, connectivity=2)


def compute_region_metrics(labels: np.ndarray, pixel_size_m: float) -> List[Dict[str, Any]]:
    """Compute area, rectangularity, and shape metrics for each region."""
    pixel_area_m2 = pixel_size_m ** 2
    candidates = []
    
    for r in regionprops(labels):
        area_px = r.area
        minr, minc, maxr, maxc = r.bbox
        w, h = maxc - minc, maxr - minr
        bbox_area = max(w * h, 1)
        
        candidates.append({
            "label": r.label,
            "area_px": area_px,
            "area_m2": area_px * pixel_area_m2,
            "rectangularity": area_px / bbox_area,
            "bbox_w": w,
            "bbox_h": h,
        })
    return candidates


def geometry_filter(
    labels: np.ndarray,
    candidates: List[Dict[str, Any]],
    min_area_m2: float = 15.0,
    min_rectangularity: float = 0.35,
) -> Tuple[np.ndarray, set]:
    """Filter regions by area and rectangularity thresholds."""
    keep = {
        c["label"] for c in candidates
        if c["area_m2"] >= min_area_m2 and c["rectangularity"] >= min_rectangularity
    }
    return np.isin(labels, list(keep)).astype(np.uint8), keep


# ---------------------------------------------------------------------------
# LiDAR processing
# ---------------------------------------------------------------------------


def robust_height_mask(
    z: np.ndarray,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    padding_m: float = 1.0,
) -> np.ndarray:
    """Return a mask that removes extreme LiDAR elevations.

    Percentile-based clipping is more robust than single-value thresholds for
    noisy LAS tiles (e.g., isolated sky returns) that can blow up DSM/mesh
    visualizations. ``padding_m`` keeps a small buffer around the percentile
    range so we do not trim legitimate tall structures.
    """

    finite = np.isfinite(z)
    if not finite.any():
        return finite

    trimmed = z[finite]
    lo = np.percentile(trimmed, np.clip(lower_pct, 0.0, 100.0)) - float(padding_m)
    hi = np.percentile(trimmed, np.clip(upper_pct, 0.0, 100.0)) + float(padding_m)
    return finite & (z >= lo) & (z <= hi)


def las_to_dsm(
    las_path: str,
    out_shape: Tuple[int, int],
    transform: Affine,
) -> np.ndarray:
    """Rasterize LAS file to DSM aligned with ortho transform."""
    if laspy is None:
        raise ImportError("laspy is required for LiDAR processing")

    las = laspy.read(las_path)
    xs, ys, zs = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)

    # Drop extreme height outliers (e.g., stray sky returns) before rasterizing
    mask = robust_height_mask(zs)
    if not np.any(mask):
        return np.full(out_shape, np.nan, dtype=np.float32)

    xs, ys, zs = xs[mask], ys[mask], zs[mask]

    col = ((xs - transform.c) / transform.a).astype(np.int32)
    row = ((ys - transform.f) / transform.e).astype(np.int32)

    H, W = out_shape
    dsm = np.full((H, W), np.nan, dtype=np.float32)

    valid = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    for r, c, z in zip(row[valid], col[valid], zs[valid]):
        if np.isnan(dsm[r, c]) or z > dsm[r, c]:
            dsm[r, c] = z

    return dsm


def region_lidar_stats(labels: np.ndarray, dsm: np.ndarray) -> Dict[int, Dict[str, float]]:
    """Compute height statistics per labeled region."""
    stats = {}
    for lbl in np.unique(labels):
        if lbl == 0:
            continue
        mask = labels == lbl
        vals = dsm[mask]
        vals = vals[~np.isnan(vals)]
        total_px = int(mask.sum())
        
        if vals.size == 0:
            stats[lbl] = {"median_height": np.nan, "height_std": np.nan, "fraction_valid": 0.0}
        else:
            stats[lbl] = {
                "median_height": float(np.median(vals)),
                "height_std": float(vals.std()),
                "fraction_valid": vals.size / total_px,
            }
    return stats


def lidar_filter(
    labels: np.ndarray,
    candidates: List[Dict[str, Any]],
    keep_labels: set,
    lidar_stats: Dict[int, Dict[str, float]],
    min_height_m: float = 2.5,
    max_height_std_m: float = 5.0,
    min_fraction_valid: float = 0.3,
) -> np.ndarray:
    """Filter regions based on LiDAR height statistics."""
    final = set()
    for c in candidates:
        lbl = c["label"]
        if lbl not in keep_labels:
            continue

        s = lidar_stats.get(lbl)
        if s is None or s["fraction_valid"] < min_fraction_valid:
            final.add(lbl)  # No LiDAR data – trust geometry
            continue

        if s["median_height"] < min_height_m:
            continue  # Too close to ground

        if s["height_std"] > max_height_std_m and c["rectangularity"] < 0.5:
            continue  # High variance + irregular → likely tree

        final.add(lbl)

    return np.isin(labels, list(final)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Polygonization & export
# ---------------------------------------------------------------------------

def mask_to_polygons(mask: np.ndarray, transform: Affine) -> List[Polygon]:
    """Convert binary mask to list of shapely Polygons."""
    polys = []
    for geom, val in rasterio.features.shapes(mask.astype(np.uint8), transform=transform):
        if val != 1:
            continue
        g = shape(geom)
        if isinstance(g, Polygon):
            polys.append(g)
        elif isinstance(g, MultiPolygon):
            polys.extend(g.geoms)
    return polys


def clean_polygons(
    polygons: List[Polygon],
    min_area_m2: float,
    simplify_tolerance: float,
) -> List[Polygon]:
    """Simplify polygons and remove small holes."""
    clean = []
    for poly in polygons:
        if poly.area < min_area_m2:
            continue
        p = poly.simplify(simplify_tolerance, preserve_topology=True)
        if isinstance(p, Polygon):
            holes = [r for r in p.interiors if Polygon(r).area > min_area_m2 / 4]
            clean.append(Polygon(p.exterior, holes))
        elif isinstance(p, MultiPolygon):
            clean.extend(sub for sub in p.geoms if sub.area >= min_area_m2)
    return clean


def export_geojson(
    polygons: List[Polygon],
    output_path: str,
    crs: str,
    tile_id: str = "unknown",
) -> gpd.GeoDataFrame:
    """Export polygons to GeoJSON."""
    records = [{"geometry": p, "tile_id": tile_id, "area_m2": p.area} for p in polygons]
    gdf = gpd.GeoDataFrame(records, crs=crs)
    gdf.to_file(output_path, driver="GeoJSON")
    return gdf


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def postprocess_mask(
    sam_mask: np.ndarray,
    transform: Optional[Affine],
    pixel_size_m: float,
    *,
    morph_kernel: int = 3,
    min_area_m2: float = 15.0,
    min_rectangularity: float = 0.35,
    dsm: Optional[np.ndarray] = None,
    min_height_m: float = 2.5,
    max_height_std_m: float = 5.0,
    min_fraction_valid: float = 0.3,
) -> Tuple[np.ndarray, List[Polygon], List[Dict[str, Any]], Dict[int, Dict[str, float]], Dict[str, Any]]:
    """Run full building footprint extraction pipeline.

    Returns:
        (final_mask, polygons, candidates, lidar_stats, qa_stats)
    """
    # 1. Clean and label
    binary = ensure_binary(sam_mask)
    clean = morphology_clean(binary, kernel_size=morph_kernel)
    labels = label_regions(clean)

    # 2. Geometry filter
    candidates = compute_region_metrics(labels, pixel_size_m)
    geo_mask, keep_labels = geometry_filter(
        labels, candidates, min_area_m2=min_area_m2, min_rectangularity=min_rectangularity
    )
    after_geo = int(label_regions(geo_mask).max())

    # 3. LiDAR filter (optional)
    lidar_stats_dict: Dict[int, Dict[str, float]] = {}
    if dsm is not None:
        lidar_stats_dict = region_lidar_stats(labels, dsm)
        final_mask = lidar_filter(
            labels, candidates, keep_labels, lidar_stats_dict,
            min_height_m=min_height_m,
            max_height_std_m=max_height_std_m,
            min_fraction_valid=min_fraction_valid,
        )
    else:
        final_mask = geo_mask

    # 4. Polygonize
    polygons: List[Polygon] = []
    if transform is not None:
        polygons = mask_to_polygons(final_mask, transform)
        tol = pixel_size_m * 0.5
        polygons = clean_polygons(polygons, min_area_m2, tol)

    # 5. QA stats
    final_regions = int(label_regions(final_mask).max())
    qa_stats = {
        "input_regions": len(candidates),
        "after_geometry_filter": after_geo,
        "final_regions": final_regions,
        "removed_by_area": sum(1 for c in candidates if c["area_m2"] < min_area_m2),
        "removed_by_rectangularity": sum(1 for c in candidates if c["rectangularity"] < min_rectangularity),
        "removed_by_lidar_height": max(after_geo - final_regions, 0),
        "removed_by_lidar_std": max(after_geo - final_regions, 0),
    }

    return final_mask, polygons, candidates, lidar_stats_dict, qa_stats
