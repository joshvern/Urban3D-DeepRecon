#!/usr/bin/env python3

"""Download and extract reference datasets used by CityLens.

Currently supports:
- NYC county building footprints (5 borough counties): Bronx, Kings, New York, Queens, Richmond
- SAM2.1 assets (config + checkpoints)

Usage:
  venv/bin/python scripts/download_reference_data.py --nyc-counties
  venv/bin/python scripts/download_reference_data.py --nyc-counties --data-dir data
  venv/bin/python scripts/download_reference_data.py --counties Kings Bronx
    venv/bin/python scripts/download_reference_data.py --sam2-small

Notes:
- This script is intentionally separate from the Streamlit app so the dashboard
  doesn't unexpectedly download large datasets during an interactive session.
"""

from __future__ import annotations

import argparse
import os
import zipfile

import requests
from tqdm import tqdm


NYC_COUNTY_FOOTPRINT_ZIPS: dict[str, str] = {
    "Bronx": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Bronx_Building_Footprints.zip",
    "Kings": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Kings_Building_Footprints.zip",
    "New York": "https://gisdata.ny.gov/GISData/State/Building_Footprints/New_York_Building_Footprints.zip",
    "Queens": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Queens_Building_Footprints.zip",
    "Richmond": "https://gisdata.ny.gov/GISData/State/Building_Footprints/Richmond_Building_Footprints.zip",
}


SAM2_SMALL_CFG_URL = "https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_s.yaml"
SAM2_LARGE_CFG_URL = "https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_SMALL_CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
SAM2_LARGE_CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"


def _download(url: str, dest_path: str) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"

    safe_url = url.replace(" ", "%20")

    with requests.get(safe_url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))

        with open(tmp_path, "wb") as f:
            if total > 0:
                bar = tqdm(total=total, unit="B", unit_scale=True, desc=os.path.basename(dest_path))
            else:
                bar = None

            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                if bar is not None:
                    bar.update(len(chunk))

            if bar is not None:
                bar.close()

    os.replace(tmp_path, dest_path)


def _extract_zip(zip_path: str, dest_dir: str) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def _ensure_county(*, county: str, url: str, data_dir: str, keep_zips: bool) -> str:
    dest_dir = os.path.join(data_dir, f"{county}_Building_Footprints")
    os.makedirs(dest_dir, exist_ok=True)

    zip_name = url.split("/")[-1]
    zip_path = os.path.join(dest_dir, zip_name)

    if not os.path.exists(zip_path):
        print(f"Downloading {county}…")
        _download(url, zip_path)
    else:
        print(f"✓ {county} ZIP already present")

    # Always extract if the .gdb isn't present yet
    gdb_path = os.path.join(dest_dir, f"{county}_Building_Footprints.gdb")
    if not os.path.exists(gdb_path):
        print(f"Extracting {county}…")
        _extract_zip(zip_path, dest_dir)
    else:
        print(f"✓ {county} GDB already extracted")

    if not keep_zips and os.path.exists(zip_path):
        try:
            os.remove(zip_path)
            print(f"✓ Removed ZIP: {os.path.basename(zip_path)}")
        except OSError:
            pass

    return gdb_path


def _ensure_sam2_assets(*, app_dir: str, which: str) -> None:
    """Ensure SAM2 config+checkpoint exist under app_dir."""
    app_dir = os.path.abspath(app_dir)
    cfg_dir = os.path.join(app_dir, "configs", "sam2.1")
    os.makedirs(cfg_dir, exist_ok=True)

    if which == "small":
        cfg_url = SAM2_SMALL_CFG_URL
        ckpt_url = SAM2_SMALL_CKPT_URL
        cfg_path = os.path.join(cfg_dir, "sam2.1_hiera_s.yaml")
        ckpt_path = os.path.join(app_dir, "sam2.1_hiera_small.pt")
    elif which == "large":
        cfg_url = SAM2_LARGE_CFG_URL
        ckpt_url = SAM2_LARGE_CKPT_URL
        cfg_path = os.path.join(cfg_dir, "sam2.1_hiera_l.yaml")
        ckpt_path = os.path.join(app_dir, "sam2.1_hiera_large.pt")
    else:
        raise ValueError(f"unknown SAM2 assets: {which}")

    if not os.path.exists(cfg_path):
        print(f"Downloading SAM2 config ({which})…")
        _download(cfg_url, cfg_path)
    else:
        print(f"✓ SAM2 config present: {os.path.relpath(cfg_path, app_dir)}")

    if not os.path.exists(ckpt_path):
        print(f"Downloading SAM2 checkpoint ({which})…")
        _download(ckpt_url, ckpt_path)
    else:
        print(f"✓ SAM2 checkpoint present: {os.path.relpath(ckpt_path, app_dir)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download reference data for CityLens")
    parser.add_argument("--data-dir", default="data", help="Target data directory (default: data)")
    parser.add_argument("--app-dir", default=".", help="App directory for model assets (default: .)")
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep downloaded ZIP files after extraction (default: delete ZIPs to save space)",
    )
    parser.add_argument(
        "--nyc-counties",
        action="store_true",
        help="Download/extract the 5 NYC borough county building footprints",
    )
    parser.add_argument(
        "--sam2-small",
        action="store_true",
        help="Download SAM2.1 small config + checkpoint into the app directory",
    )
    parser.add_argument(
        "--sam2-large",
        action="store_true",
        help="Download SAM2.1 large config + checkpoint into the app directory",
    )
    parser.add_argument(
        "--counties",
        nargs="*",
        default=None,
        help="Optional override list of counties (e.g. --counties Kings Bronx)",
    )

    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    os.makedirs(data_dir, exist_ok=True)

    if not args.nyc_counties and not args.counties and not args.sam2_small and not args.sam2_large:
        parser.print_help()
        return 2

    if args.nyc_counties or args.counties:
        if args.counties:
            counties = args.counties
        else:
            counties = ["Bronx", "Kings", "New York", "Queens", "Richmond"]

        unknown = [c for c in counties if c not in NYC_COUNTY_FOOTPRINT_ZIPS]
        if unknown:
            print(f"Unknown counties: {unknown}")
            print(f"Supported: {list(NYC_COUNTY_FOOTPRINT_ZIPS.keys())}")
            return 2

        for county in counties:
            _ensure_county(
                county=county,
                url=NYC_COUNTY_FOOTPRINT_ZIPS[county],
                data_dir=data_dir,
                keep_zips=bool(args.keep_zips),
            )

    if args.sam2_small:
        _ensure_sam2_assets(app_dir=args.app_dir, which="small")

    if args.sam2_large:
        _ensure_sam2_assets(app_dir=args.app_dir, which="large")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
