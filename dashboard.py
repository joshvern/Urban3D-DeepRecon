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

from src.nysgis_api import NYSGISAPI
from src.segmentation import (
    smp_inference_segmentation,
    sam2_inference_segmentation,
    unet_patch_inference_segmentation,
)
from src.jp2_to_tif import convert_jp2_to_tif
from src.postprocess import postprocess_mask, las_to_dsm


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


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
    """Run the selected segmentation model and cache outputs per tile/model."""

    cache = st.session_state.setdefault("seg_cache", {})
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
    cached_path = cache.get(key)
    if cached_path and os.path.exists(cached_path):
        return cached_path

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
        postproc_min_rect = st.number_input("Min rectangularity", min_value=0.0, max_value=1.0, value=0.25, step=0.01, format="%.2f", help="0=any shape, 1=perfect rectangle")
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

    # Initialize session state for caching segmentation results
    if "cached_seg" not in st.session_state:
        st.session_state.cached_seg = None  # {tile_id, seg_path, seg_mask, ortho_tif_path, lidar_path, pixel_size_m, dsm_transform}

    # Run segmentation (downloads data + runs model)
    if run_clicked:
        try:
            with st.spinner("Resolving tile and downloading data..."):
                tile_id, lidar_path, ortho_tif_path = prepare_tile_for_address(address)

            st.success(f"Data ready for tile {tile_id}.")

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

        should_run_postproc = enable_postproc and (run_clicked or rerun_postproc)
        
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
                except Exception as e:
                    st.warning(f"Post-processing error: {e}")
                    postproc_mask = None
        elif "cached_postproc" in st.session_state:
            # Use cached post-proc results
            pp = st.session_state.cached_postproc
            postproc_mask = pp.get("postproc_mask")
            qa_stats = pp.get("qa_stats", {})
            geojson_path = pp.get("geojson_path")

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

        st.markdown("**Optional 3D Reconstruction (run in terminal):**")
        st.code(
            f"python -m src.reconstruction --input {lidar_path} "
            f"--output data/{tile_id}_mesh.ply --depth 9",
            language="bash",
        )


if __name__ == "__main__":
    main()
