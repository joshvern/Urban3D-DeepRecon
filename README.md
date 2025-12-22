# Citylens (Urban3D-DeepRecon)

## TL;DR
Citylens is a production-oriented ML pipeline for urban analysis that combines LiDAR point clouds and orthophotos to generate segmentation, change detection, and lightweight 3D reconstruction outputs. It is built for geospatial workflows (tiling, reprojection/CRS alignment) and interactive inspection in Streamlit. A live demo is available at https://citylens.dev.

## Live Demo
https://citylens.dev

## Screenshots
<p>
   <img src="assets/overview.png" alt="Overview" width="900" />
</p>

<p>
   <img src="assets/urban_change.png" alt="Urban change" width="900" />
</p>

<p>
   <img src="assets/3d_mesh.png" alt="3D mesh" width="900" />
</p>

## What this repository contains
- End-to-end ML pipeline (segmentation → change detection → 3D reconstruction)
- Models: U-Net, SAM, SAM2
- Geospatial data processing (orthophotos, LiDAR, CRS alignment)
- Interactive visualization (Streamlit)

## How it works (high level)
1. Select an area of interest and (optionally) a before/after baseline.
2. Retrieve and normalize imagery + LiDAR into a consistent tiling scheme and CRS.
3. Run segmentation inference to produce georeferenced masks.
4. Compare baselines to compute added/removed change layers.
5. Convert LiDAR into terrain/height products and a lightweight 3D representation.
6. Visualize and export overlays, vectors, and 3D outputs.

## Local development (minimal)
1. Create and activate a Python environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app locally:
   ```bash
   streamlit run dashboard.py
   ```

## Documentation
- docs/architecture.md
