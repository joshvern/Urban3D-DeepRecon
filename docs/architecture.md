# Citylens Architecture

## System Overview
Citylens is a production-oriented machine learning system for urban analysis that fuses two complementary geospatial modalities:

- **Orthophotos** (high-resolution overhead imagery) provide rich semantic cues for mapping buildings, roads, and land cover.
- **LiDAR point clouds** provide reliable elevation/structure signals that are robust to lighting conditions and improve height-aware reasoning.

The system is organized as an end-to-end pipeline that produces:

- Semantic masks (e.g., buildings) from imagery
- Change layers across time (added/removed structures)
- Lightweight 3D terrain/height products suitable for interactive visualization

Citylens is designed to be reproducible, modular (model backends can be swapped), and operationally simple (stateless execution with explicit inputs/outputs).

## Data Flow
1. **User input**
   - The user selects an area of interest (AOI) and, when applicable, a temporal baseline (e.g., “before” and “after”).
   - The user may also provide prompts or parameters that influence segmentation and export formats.

2. **Data retrieval**
   - Orthophotos and LiDAR tiles are fetched from configured data sources or local caches.
   - Inputs are validated for expected geospatial metadata (CRS, bounds) and converted into internal representations (rasters/arrays for imagery and point sets/grids for LiDAR).

3. **Segmentation inference**
   - Imagery is tiled into model-friendly chips.
   - A segmentation backend (U-Net, SAM, or SAM2) produces per-tile masks.
   - Masks are mosaicked back into a georeferenced output aligned to the AOI.

4. **Change detection**
   - The system normalizes baselines (spatial alignment, resolution, and mask semantics).
   - It computes “added/removed/unchanged” layers via mask differencing and post-processing (connected components, noise removal, and geometry conversion).
   - Outputs are generated as raster overlays and/or vector features (polygons) for downstream use.

5. **3D reconstruction**
   - LiDAR points are converted into terrain/height products (e.g., a gridded surface) for visualization and analysis.
   - A lightweight 3D representation is produced (mesh/point-based), prioritizing interactive performance and clear visual interpretability.

6. **Visualization**
   - The Streamlit UI renders imagery and overlays, allows toggling layers (segmentation, changes), and presents 3D views.
   - Outputs are exposed in user-friendly forms (images, vector files, meshes) for export.

## Key Design Decisions
**Why LiDAR + imagery**
- Imagery is strong for semantics (texture, roof outlines) while LiDAR is strong for elevation and geometry. Combining them improves robustness and reduces ambiguity (e.g., shadows, similar textures).

**Why multiple segmentation backends**
- Different contexts benefit from different models:
  - U-Net offers predictable performance and simpler dependencies.
  - SAM/SAM2 offer stronger zero-shot and promptable segmentation behavior.
- A backend abstraction enables experimentation, regression testing, and future upgrades without rewriting the pipeline.

**Why DSM-like surfaces instead of full photogrammetry**
- Dense photogrammetry is compute-heavy, sensitive to imagery capture geometry, and introduces significant operational complexity.
- A LiDAR-driven gridded surface provides a reliable height product and supports lightweight 3D visualization with a better cost/latency profile for interactive usage.

**Why stateless design**
- Stateless execution (explicit inputs → deterministic outputs) makes it easier to:
  - scale horizontally when needed
  - reproduce runs
  - minimize operational coupling between sessions
  - avoid fragile server-side state and reduce failure modes

## Constraints & Tradeoffs
- **Ephemeral disk**: large intermediate rasters/tiles may need to be recomputed if not persisted externally; caching improves UX but should not be relied upon as durable storage.
- **Large model artifacts**: segmentation models can be hundreds of MB; startup time and storage footprint must be managed carefully.
- **CRS alignment**: imagery and LiDAR may arrive in different CRSs; incorrect reprojection or grid alignment causes systematic overlay errors.
- **Latency vs cost**: higher-resolution tiling and stronger models improve quality but increase runtime; interactive usage requires carefully chosen defaults and caching.

## Extension Points
- **Swapping segmentation models**: add a new backend behind the segmentation interface (pre/post-processing + inference).
- **Adding new temporal baselines**: support additional “before/after” sources or multi-temporal sequences (trend analysis).
- **Exporting outputs downstream**: integrate exporters for GIS workflows (vector formats, tiled rasters, 3D meshes) and/or hooks for external processing.

## Non-goals
- Citylens is not intended to be a full GIS platform.
- Citylens is not intended to provide authoritative cadastral boundaries or legal determinations.
- Citylens is not intended to replace high-fidelity, survey-grade 3D reconstruction pipelines.
- Citylens is not intended to guarantee completeness/accuracy across all geographies, sensors, or acquisition conditions.
