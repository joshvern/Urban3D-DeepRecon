#!/usr/bin/env python3

"""Small demo script for NYSGISAPI.

Run from the project root:

    python scripts/example_nysgis_usage.py

This will geocode an example NYC address, find the corresponding
NYC Topobathymetric 2017 LAS tile, and print both the LiDAR
and 2024 ortho URLs inferred from the shared tile ID.
"""

import os
import sys
import argparse

# Ensure src/ is on the path when running as a script
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from nysgis_api import NYSGISAPI  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Look up NYS LiDAR + 2024 ortho assets for a given NYC address "
            "using the NYSGISAPI helper."
        )
    )
    parser.add_argument(
        "--address",
        type=str,
        default="100 E 21st St, Brooklyn, NY 11226",
        help=(
            "USPS-style address to geocode (default: '100 E 21st St, "
            "Brooklyn, NY 11226')."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api = NYSGISAPI()

    address = args.address
    lidar_tile, ortho_zip_url = api.get_assets_for_address(address)

    print("--- Assets for address ---")
    print("Address:", address)
    print("Tile ID:", lidar_tile.tile_id)
    print("LiDAR filename:", lidar_tile.filename)
    print("LiDAR URL:", lidar_tile.direct_url)
    print("Ortho ZIP:", ortho_zip_url)


if __name__ == "__main__":
    main()
