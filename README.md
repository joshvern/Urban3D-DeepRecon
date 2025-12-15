# Urban3D-DeepRecon

Urban3D-DeepRecon is a deep learning–driven pipeline for 3D urban reconstruction that fuses LiDAR point cloud data with satellite imagery. This project demonstrates advanced techniques in semantic segmentation using a U-Net architecture, 3D reconstruction using Open3D, and interactive mesh visualization. It’s designed to showcase skills in handling large geospatial datasets, applying deep learning for image segmentation, and reconstructing detailed 3D models for urban environments.

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data Ingestion](#data-ingestion)
- [Pipeline Execution](#pipeline-execution)
- [Segmentation Model](#segmentation-model)
- [Exploratory Analysis](#exploratory-analysis)
- [Contributing](#contributing)
- [License](#license)
 - [NYS GIS Integration](#nys-gis-integration)

## Overview

This repository implements a modular pipeline that consists of:

1. **Data Ingestion & Preprocessing:**  
   Downloads LiDAR and satellite imagery datasets using the provided script.
2. **Semantic Segmentation:**  
   Uses a U-Net model to segment satellite imagery. The module supports both training (with a dummy training loop using a pseudo‑mask) and inference.
3. **3D Reconstruction:**  
   Processes LiDAR data with Open3D to generate a 3D mesh of the urban scene.
4. **Visualization:**  
   Provides interactive visualization of the reconstructed 3D mesh.

## Repository Structure

```plaintext
Urban3D-DeepRecon/
├── LICENSE
├── README.md
├── .gitignore
├── requirements.txt
├── main.py
├── data/                      # Raw downloaded data (LiDAR, satellite images)
├── notebooks/                 # Jupyter Notebooks for exploratory data analysis
│   └── exploratory_analysis.ipynb
├── scripts/                   # Utility scripts
│   └── data_ingest.py         # Downloads sample datasets
└── src/                       # Source code for the project
    ├── __init__.py
    ├── config.py            # Configuration parameters and dataset URLs
    ├── segmentation.py      # Segmentation module using U-Net (supports training & inference)
    ├── unet.py              # U-Net architecture implementation
    ├── reconstruction.py    # LiDAR 3D reconstruction module using Open3D
    └── visualization.py     # 3D mesh visualization utilities
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone Urban3D-DeepRecon
   cd Urban3D-DeepRecon
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate 
   ```

3. **Install the dependencies:**
   ```bash
   pip install --upgrade setuptools
   pip install -r requirements.txt
   ```
   - SAM2.1 is included via a git dependency (`facebookresearch/sam2`). If you want to skip SAM2, remove that line from `requirements.txt` or install selectively.
   - For SAM 2.1 checkpoints/configs used by the CLI and dashboard defaults (hiera_small is the default, hiera_large is optional):
      ```bash
      # Quick way: downloads both small + large configs/checkpoints
      make sam2-assets

      # Manual (if you prefer):
      mkdir -p configs/sam2.1
      curl -L -o configs/sam2.1/sam2.1_hiera_s.yaml \
         https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_s.yaml
      curl -L -o configs/sam2.1/sam2.1_hiera_l.yaml \
         https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_l.yaml
      curl -L -o sam2.1_hiera_small.pt \
         https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
      curl -L -o sam2.1_hiera_large.pt \
         https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
      ```

\## Data Ingestion

Before running the pipeline, download the required datasets (LiDAR and satellite imagery):

```bash
python scripts/data_ingest.py
```

> **Note:** The URLs in `src/config.py` are placeholders. Update them with actual dataset URLs from sources such as [OpenTopography](https://opentopography.org/) for LiDAR data and the [Copernicus Open Access Hub](https://scihub.copernicus.eu/) for satellite imagery.

## Pipeline Execution

You can run the entire pipeline sequentially using the main runner:

```bash
python main.py
```

This will:
- Run the segmentation module on the satellite image.
- Perform 3D reconstruction from the LiDAR data.
- Launch an interactive visualization window to inspect the reconstructed 3D mesh.

Alternatively, run individual modules:

- **Segmentation (Inference):**
   ```bash
   # U-Net (custom)
   python -m src.segmentation --mode inference --method unet --input data/sample_satellite.tif --output segmentation_output.png

   # SMP U-Net (ResNet34 encoder)
   python -m src.segmentation --mode inference --method smp --input data/sample_satellite.tif --output segmentation_output.png

   # SAM v1
   python -m src.segmentation --mode inference --method sam --model_type vit_h --checkpoint sam_vit_h_4b8939.pth --input data/sample_satellite.tif --output segmentation_output.png

   # SAM v2.1 (SAM2)
   python -m src.segmentation --mode inference --method sam2 \
      --sam2_cfg configs/sam2.1/sam2.1_hiera_s.yaml \
      --sam2_checkpoint sam2.1_hiera_small.pt \
      --input data/sample_satellite.tif --output segmentation_output.png
   ```
- **Segmentation (Training):**
  ```bash
  python -m src.segmentation --mode train --input data/sample_satellite.tif --epochs 5 --lr 1e-3
  ```
- **3D Reconstruction:**
  ```bash
  python -m src.reconstruction --input data/sample_lidar.las --output output_mesh.ply --depth 9
  ```
- **Visualization:**
  ```bash
  python -m src.visualization --input output_mesh.ply
  ```

## NYS GIS Integration

The project can be configured to use New York State LiDAR and orthophoto/NAIP imagery from the NYS GIS Clearinghouse and related sources.

1. **Configure NYS dataset URLs in `src/config.py`:**
   - Set `DATASETS["lidar"]` to a LiDAR LAS/LAZ tile download URL for your county from the NYS GIS Clearinghouse or USGS 3DEP.
   - Set `DATASETS["satellite"]` to a NYS orthophoto or NAIP GeoTIFF URL covering the same area.
   - Keep the default outputs in the `data/` directory (`sample_lidar.las` and `sample_satellite.tif`).
   - Ensure both datasets share a consistent coordinate reference system, typically **NAD83 / New York State Plane** for NYS products, so they align spatially.

2. **Download LiDAR and satellite data into `data/`:**
   ```bash
   python scripts/data_ingest.py
   ```

3. **Run segmentation on the NYS satellite imagery:**
   ```bash
   python -m src.segmentation --mode inference --input data/sample_satellite.tif --output segmentation_output.png
   ```
   This generates a building/road segmentation mask from the NYS imagery.

4. **Run 3D reconstruction on the NYS LiDAR:**
   ```bash
   python -m src.reconstruction --input data/sample_lidar.las --output output_mesh.ply --depth 9
   ```

5. **Visualize the reconstructed mesh (optionally with texture workflows):**
   ```bash
   python -m src.visualization --input output_mesh.ply
   ```
   Inspect the mesh to verify that urban features (buildings, roads, etc.) align with NYS ground truth.

6. **Document provenance for traceability:**
   - Record the **county**, **flight year**, data provider, and CRS for each run (e.g., in a separate `docs/nys_run_metadata.md` or your experiment log).
   - This ensures results remain reproducible and clearly linked to specific NYS GIS data products.

## Segmentation Model

The segmentation module uses a U-Net architecture defined in `src/unet.py`. It supports:
- **Training Mode:** A dummy training loop with a pseudo‑mask generated via thresholding the input satellite image.
- **Inference Mode:** Loads pre-trained weights (if available) to perform segmentation and outputs a binary mask.

Update the model training and dataset details as needed for your specific use case.

## Exploratory Analysis

Check out the Jupyter Notebook in the `notebooks/` folder for exploratory analysis of the satellite imagery and LiDAR data. This notebook is a great starting point to understand and visualize your datasets.

## Streamlit Dashboard Caching

The Streamlit dashboard (`dashboard.py`) now caches expensive steps such as LiDAR previews, textured terrain meshes, orthophoto RGB tensors, and OpenStreetMap queries via `st.cache_data`. This keeps GCo/Google Cloud Run instances responsive and reduces duplicate downloads.

- Cached assets live in memory per Cloud Run instance and fall back to disk inside `data/`. Re-using the same tile/address will usually be instant as long as the container stays warm.
- Use the new **"Clear cached data"** button in the sidebar if you ever need to force a re-download or rebuild during a session. From the CLI you can also run `streamlit cache clear`.
- Because Cloud Run instances have ephemeral writable storage, cached `data/` contents are best-effort. Persist long-term assets (e.g., SAM weights, frequently used tiles) in Cloud Storage if you need them across deployments.

## Deploying to Google Cloud Run (g.co/cloudrun)

The repo ships with a production-ready `Dockerfile` + `docker-entrypoint.sh` so you can deploy the Streamlit app to Cloud Run (reachable from https://g.co/cloudrun). The high-level flow is:

### Reference data bootstrap

On container startup, `docker-entrypoint.sh` will ensure the NYC county building footprints (Bronx, Kings, New York, Queens, Richmond) exist under `data/` by running:

`python scripts/download_reference_data.py --nyc-counties --data-dir /app/data`

By default, the downloader deletes the county ZIPs after extraction to save disk space. To keep them, pass `--keep-zips`.

### Model assets bootstrap (SAM2)

On container startup, `docker-entrypoint.sh` also ensures the SAM2.1 **small** config + checkpoint exist under `/app/` by running:

`python scripts/download_reference_data.py --sam2-small --app-dir /app`

- Disable this behavior by setting `SKIP_MODEL_ASSETS=1`.

This makes fresh deployments self-initializing (no manual pre-download step).

- Disable county footprint bootstrap by setting `SKIP_REFERENCE_DATA=1`.
- Note: Cloud Run instances have ephemeral disk; if you need persistence across cold starts, store these datasets in a durable volume (e.g., Cloud Storage / Filestore) and mount/sync into `data/`.

### Disk usage (orthophoto intermediates)

The dashboard may download an orthophoto ZIP per tile and extract/convert a JP2 into a GeoTIFF. By default, the app cleans up the tile ZIP and extracted JP2/sidecar files once the GeoTIFF exists.

- Set `KEEP_TILE_ARCHIVES=1` to keep those intermediates.

1. **Create an Artifact Registry repository** (one time):
   ```bash
   gcloud artifacts repositories create urban3d \
     --repository-format=docker \
     --location=us-central1
   ```
2. **Build and push the container** (Cloud Build automatically honors `.dockerignore` to keep the image small):
   ```bash
   gcloud builds submit \
     --tag us-central1-docker.pkg.dev/PROJECT_ID/urban3d/urban3d-dashboard:latest
   ```
3. **Deploy to Cloud Run (fully managed, cheapest pay-per-use option):**
   ```bash
   gcloud run deploy urban3d-dashboard \
     --image us-central1-docker.pkg.dev/PROJECT_ID/urban3d/urban3d-dashboard:latest \
     --platform managed \
     --region us-central1 \
     --allow-unauthenticated \
     --cpu 4 --memory 8Gi \
     --min-instances 0 --max-instances 1 \
     --timeout 900
   ```
   The `docker-entrypoint.sh` script automatically binds Streamlit to `$PORT` and disables CORS/XSRF so Cloud Run can serve any domain.
4. **Attach a cheap custom domain:** purchase or reuse a domain via https://g.co/domains, verify it in Cloud Run, then map it:
   ```bash
   gcloud beta run domain-mappings create \
     --service urban3d-dashboard \
     --domain demo.yourdomain.com \
     --region us-central1
   ```
   Google-managed certs will be provisioned automatically after you update DNS.
5. **(Optional) Externalize large assets:** heavy checkpoints (e.g., `sam2.1_hiera_large.pt`) can be moved to Cloud Storage and downloaded at container start-up to keep build times fast and storage costs low.

Cloud Run bills per request and per-second CPU/RAM, so the above configuration (single instance, scale-to-zero) is the most cost-effective “always available” option. If you need GPUs later, the same Docker image can be redeployed to Cloud Run GPU or GKE.

## CI/CD: GitHub Actions → Cloud Run

This repo includes a GitHub Actions workflow that builds a container, pushes it to Artifact Registry, and deploys to Cloud Run on every push to `main`:

- Workflow: [.github/workflows/deploy-cloud-run.yml](.github/workflows/deploy-cloud-run.yml)

### One-time GCP setup (recommended: Workload Identity Federation)

Run these commands locally (with `gcloud` authenticated) to create a deploy service account and allow GitHub Actions to impersonate it without storing a JSON key.

```bash
PROJECT_ID="citylens-001"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

POOL="github-pool"
PROVIDER="github-provider"
SA_NAME="github-deployer"
REPO="joshvern/Urban3D-DeepRecon"

gcloud iam service-accounts create "$SA_NAME" --project "$PROJECT_ID"
SA_EMAIL="$SA_NAME@$PROJECT_ID.iam.gserviceaccount.com"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
   --member "serviceAccount:$SA_EMAIL" --role "roles/run.admin"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
   --member "serviceAccount:$SA_EMAIL" --role "roles/artifactregistry.writer"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
   --member "serviceAccount:$SA_EMAIL" --role "roles/iam.serviceAccountUser"

gcloud iam workload-identity-pools create "$POOL" \
   --project="$PROJECT_ID" --location="global" \
   --display-name="GitHub Actions Pool"

gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
   --project="$PROJECT_ID" --location="global" \
   --workload-identity-pool="$POOL" \
   --display-name="GitHub Provider" \
   --issuer-uri="https://token.actions.githubusercontent.com" \
   --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository"

gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
   --project="$PROJECT_ID" \
   --role="roles/iam.workloadIdentityUser" \
   --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$REPO"

echo "WIF provider: projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER"
echo "Service account: $SA_EMAIL"
```

### GitHub repo secrets

In GitHub → Settings → Secrets and variables → Actions, add:

- `GCP_WIF_PROVIDER`: the provider string printed above (starts with `projects/.../providers/...`)
- `GCP_SERVICE_ACCOUNT`: the service account email (e.g. `github-deployer@citylens-001.iam.gserviceaccount.com`)

After that, pushes to `main` will deploy `urban3d-dashboard` to Cloud Run.

## Contributing

Contributions, feedback, and suggestions are welcome! If you have any ideas or improvements, please open an issue or submit a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
