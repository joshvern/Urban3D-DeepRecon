#!/usr/bin/env python3

"""Simple Streamlit dashboard for Urban3D-DeepRecon NYS workflow.

Features:
- Take a NYC address as input.
- Use NYSGISAPI to resolve the matching LiDAR + ortho tile.
- Download the LAS and ortho ZIP to data/.
- Extract the GeoTIFF and run U-Net patch-based segmentation.
- Render the orthophoto and segmentation mask side by side.

Run from the project root:

    streamlit run dashboard.py
"""

import os
import zipfile
from typing import Tuple

import numpy as np
import rasterio
from PIL import Image
import streamlit as st

from src.nysgis_api import NYSGISAPI
from src.segmentation import unet_patch_inference_segmentation
from src.jp2_to_tif import convert_jp2_to_tif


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

    # Extract first GeoTIFF or JP2 from ZIP
    st.write("Extracting orthophoto from ortho ZIP (TIF or JP2)...")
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


def run_segmentation(ortho_tif_path: str, tile_id: str) -> str:
    """Run U-Net patch-based segmentation on the orthophoto."""
    seg_output_path = os.path.join(DATA_DIR, f"{tile_id}_segmentation.png")
    if not os.path.exists(seg_output_path):
        unet_patch_inference_segmentation(ortho_tif_path, seg_output_path)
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
        and 2024 ortho tile, then run the U-Net segmentation pipeline
        to produce a building/road mask.
        """
    )

    # Sidebar: run label and address configuration
    st.sidebar.title("Run Configuration")
    run_name = st.sidebar.text_input("Run name", value="NYS Urban Tile Demo")
    default_address = "100 E 21st St, Brooklyn, NY 11226"
    address = st.sidebar.text_input("NYC address", value=default_address)
    run_clicked = st.sidebar.button("Fetch tile and run segmentation")

    # Show current selection in the sidebar for quick reference
    st.sidebar.markdown("---")
    st.sidebar.subheader("Current selection")
    st.sidebar.write(f"**Name:** {run_name}")
    st.sidebar.write(f"**Address:** {address}")

    if run_clicked:
        try:
            with st.spinner("Resolving tile and downloading data..."):
                tile_id, lidar_path, ortho_tif_path = prepare_tile_for_address(address)

            st.success(f"Data ready for tile {tile_id}.")

            with st.spinner("Running segmentation (U-Net patch inference)..."):
                seg_path = run_segmentation(ortho_tif_path, tile_id)

            st.success("Segmentation complete.")

            # Display orthophoto and segmentation
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Orthophoto (NYS 2024)")
                ortho_img = load_ortho_as_image(ortho_tif_path)
                st.image(ortho_img, use_container_width=True)

            with col2:
                st.subheader("Segmentation Mask (U-Net)")
                seg_img = Image.open(seg_path)
                st.image(seg_img, use_container_width=True)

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
        except Exception as exc:  # pragma: no cover - UI error surface
            st.error(f"Error while processing address: {exc}")


if __name__ == "__main__":
    main()
