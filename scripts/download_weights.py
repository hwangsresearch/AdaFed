"""
Automated model weight downloader for Heterogeneous AD models.

Downloads pretrained weights from various sources:
- AWS S3 (TransFuser)
- Google Drive (VAD)
- GitHub Releases (UniAD)
- Direct HTTP (InterFuser, TCP)

Usage:
    python scripts/download_weights.py --model all
    python scripts/download_weights.py --model tcp transfuser interfuser
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"


# =====================================================================
# Model weight sources
# =====================================================================

WEIGHT_SOURCES = {
    "transfuser": {
        "url": "https://s3.eu-central-1.amazonaws.com/avg-projects/transfuser/models_2022.zip",
        "type": "zip",
        "description": "TransFuser pretrained models (AWS S3)",
        "target_dir": WEIGHTS_DIR / "transfuser",
    },
    "uniad_track_map": {
        "url": "https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/uniad_base_track_map.pth",
        "type": "file",
        "description": "UniAD Stage 1 - Track + Map",
        "target_dir": WEIGHTS_DIR / "uniad",
        "filename": "uniad_base_track_map.pth",
    },
    "uniad_e2e": {
        "url": "https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth",
        "type": "file",
        "description": "UniAD Stage 2 - End-to-End",
        "target_dir": WEIGHTS_DIR / "uniad",
        "filename": "uniad_base_e2e.pth",
    },
    "vad_tiny": {
        "gdrive_id": "1KgCC_wFqPH0CQqdr6Pp2smBX5ARPaqne",
        "type": "gdrive",
        "description": "VAD-Tiny (ResNet50)",
        "target_dir": WEIGHTS_DIR / "vad",
        "filename": "vad_tiny.pth",
    },
    "vad_base": {
        "gdrive_id": "1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS",
        "type": "gdrive",
        "description": "VAD-Base (ResNet50)",
        "target_dir": WEIGHTS_DIR / "vad",
        "filename": "vad_base.pth",
    },
}

# Model groups for convenience
MODEL_GROUPS = {
    "tcp": [],  # TCP weights need to be obtained from training or authors
    "transfuser": ["transfuser"],
    "interfuser": [],  # InterFuser weights need to be obtained from authors
    "lav": [],  # LAV weights via Box link (manual)
    "reasonnet": [],  # ReasonNet via DOS benchmark
    "vad": ["vad_tiny", "vad_base"],
    "uniad": ["uniad_track_map", "uniad_e2e"],
    "all": list(WEIGHT_SOURCES.keys()),
}


def download_file(url: str, target_path: Path, description: str = "") -> bool:
    """Download a file with progress bar."""
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists():
        print(f"  [SKIP] Already exists: {target_path}")
        return True

    print(f"  Downloading: {description or url}")
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(target_path, "wb") as f, tqdm(
            total=total_size, unit="B", unit_scale=True, desc=target_path.name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        print(f"  [OK] Saved to: {target_path}")
        return True

    except requests.RequestException as e:
        print(f"  [ERROR] Download failed: {e}")
        if target_path.exists():
            target_path.unlink()
        return False


def download_gdrive(gdrive_id: str, target_path: Path,
                    description: str = "") -> bool:
    """Download from Google Drive using gdown."""
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists():
        print(f"  [SKIP] Already exists: {target_path}")
        return True

    print(f"  Downloading from Google Drive: {description}")
    try:
        import gdown
        gdown.download(id=gdrive_id, output=str(target_path), quiet=False)
        if target_path.exists():
            print(f"  [OK] Saved to: {target_path}")
            return True
        else:
            print(f"  [ERROR] File not created")
            return False
    except Exception as e:
        print(f"  [ERROR] gdown failed: {e}")
        return False


def download_and_extract_zip(url: str, target_dir: Path,
                             description: str = "") -> bool:
    """Download a zip file and extract it."""
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "download.zip"

    # Check if already extracted (any .pth file exists)
    if any(target_dir.glob("**/*.pth")):
        print(f"  [SKIP] Weights already exist in: {target_dir}")
        return True

    success = download_file(url, zip_path, description)
    if not success:
        return False

    print(f"  Extracting to: {target_dir}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink()  # Clean up zip
        print(f"  [OK] Extracted successfully")
        return True
    except zipfile.BadZipFile as e:
        print(f"  [ERROR] Bad zip file: {e}")
        zip_path.unlink()
        return False


def download_weight(key: str) -> bool:
    """Download a single weight source by key."""
    if key not in WEIGHT_SOURCES:
        print(f"  [WARN] Unknown weight key: {key}")
        return False

    source = WEIGHT_SOURCES[key]
    src_type = source["type"]
    description = source.get("description", key)

    print(f"\n--- {description} ---")

    if src_type == "file":
        target = source["target_dir"] / source["filename"]
        return download_file(source["url"], target, description)
    elif src_type == "zip":
        return download_and_extract_zip(
            source["url"], source["target_dir"], description
        )
    elif src_type == "gdrive":
        target = source["target_dir"] / source["filename"]
        return download_gdrive(source["gdrive_id"], target, description)
    else:
        print(f"  [ERROR] Unknown source type: {src_type}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download pretrained weights for AD models"
    )
    parser.add_argument(
        "--model", nargs="+", default=["all"],
        choices=list(MODEL_GROUPS.keys()),
        help="Which model weights to download",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Heterogeneous AD Model Weight Downloader")
    print("=" * 60)
    print(f"  Weights directory: {WEIGHTS_DIR}")

    # Collect all weight keys to download
    keys_to_download = set()
    for model in args.model:
        keys_to_download.update(MODEL_GROUPS.get(model, []))

    if not keys_to_download:
        print("\n  No weights to download for the selected models.")
        print("  Some models require manual weight download:")
        print("    - TCP: Contact authors or train from scratch")
        print("    - InterFuser: Download from README link")
        print("    - LAV: Download from Box link in repo")
        print("    - ReasonNet: Check DOS benchmark repo")
        return

    # Create weight directories
    for model in MODEL_GROUPS:
        (WEIGHTS_DIR / model).mkdir(parents=True, exist_ok=True)

    # Download
    results = {}
    for key in sorted(keys_to_download):
        results[key] = download_weight(key)

    # Summary
    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)
    for key, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  [{status}] {key}: {WEIGHT_SOURCES[key]['description']}")

    failed = [k for k, v in results.items() if not v]
    if failed:
        print(f"\n  {len(failed)} download(s) failed. Retry with:")
        print(f"  python scripts/download_weights.py --model {' '.join(failed)}")
        sys.exit(1)
    else:
        print(f"\n  All {len(results)} downloads completed successfully!")


if __name__ == "__main__":
    main()
