"""
config.py

This file holds configurable parameters and dataset URLs for the project.
"""

import os

# Define the base data directory relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Dataset URLs
#
# Update these to point to specific New York State GIS / USGS
# resources for your area of interest. Both datasets should use
# a consistent coordinate reference system (typically NAD83 /
# New York State Plane for NYS products) so that LiDAR and
# orthophoto tiles line up spatially.
#
# Examples (replace with real download URLs for your county):
#   - LiDAR (LAS/LAZ):  NYS GIS Clearinghouse or USGS 3DEP
#   - Orthophoto/NAIP:  NYS orthophoto GeoTIFF or NAIP tile
DATASETS = {
    "lidar": "https://example.ny.gov/gis/lidar/YOUR_COUNTY/YEAR/sample_tile.las",
    "satellite": "https://example.ny.gov/gis/ortho/YOUR_COUNTY/YEAR/sample_ortho.tif",
}



# Filenames for the datasets after download
FILENAMES = {
    "lidar": os.path.join(DATA_DIR, "sample_lidar.las"),
    "satellite": os.path.join(DATA_DIR, "sample_satellite.tif")
}

# Output mesh file
OUTPUT_MESH = os.path.join(BASE_DIR, "output_mesh.ply")
