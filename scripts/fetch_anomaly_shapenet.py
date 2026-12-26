"""Fetch and extract ``Anomaly-ShapeNet-v2.rar`` into cold storage.

The archive is the public CC BY 4.0 Anomaly-ShapeNet v2 dataset hosted on
Hugging Face (about 3.82 GB). This helper refuses to download unless ``unar``
or ``7z`` is installed, stores the archive under
``<SIM2EDGE_COLD_DIR>/datasets/anomaly_shapenet/Anomaly-ShapeNet-v2.rar``, and
extracts it under ``<SIM2EDGE_COLD_DIR>/datasets/anomaly_shapenet/extracted``.
Use ``--check`` to inspect extractor/path availability without any network I/O.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ARCHIVE_NAME = "Anomaly-ShapeNet-v2.rar"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/Chopper233/Anomaly-ShapeNet/resolve/main/"
    f"{ARCHIVE_NAME}"
)
EXPECTED_SIZE_BYTES = 3_815_787_875


class AnomalyShapeNetFetchError(RuntimeError):
    """Raised when Anomaly-ShapeNet cannot be fetched or extracted safely."""


def default_cold_dir() -> Path:
    override = os.environ.get("SIM2EDGE_COLD_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "sim2edge_cold"


def dataset_dir(cold_dir: Path | None = None) -> Path:
    root = (cold_dir or default_cold_dir()).expanduser()
    return root / "datasets" / "anomaly_shapenet"


def find_extractor() -> tuple[str, str] | None:
    unar = shutil.which("unar")
    if unar is not None:
        return "unar", unar
    seven_zip = shutil.which("7z")
    if seven_zip is not None:
        return "7z", seven_zip
    return None


def _download_archive(url: str, destination: Path, *, timeout: float = 60.0) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "sim2edge-fetch-anomaly-shapenet/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".part",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                try:
                    while chunk := response.read(4 * 1024 * 1024):
                        handle.write(chunk)
                except BaseException:
                    handle.close()
                    temp_path.unlink(missing_ok=True)
                    raise
    except Exception as exc:
        raise AnomalyShapeNetFetchError(f"Failed to download {url}: {exc}") from exc

    if temp_path.stat().st_size == 0:
        temp_path.unlink(missing_ok=True)
        raise AnomalyShapeNetFetchError(f"Downloaded empty archive from {url}")
    temp_path.replace(destination)


def _extract_archive(tool_name: str, tool_path: str, archive: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if tool_name == "unar":
        command = [tool_path, "-o", str(extract_dir), str(archive)]
    else:
        command = [tool_path, "x", "-y", f"-o{extract_dir}", str(archive)]
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise AnomalyShapeNetFetchError(
            f"Failed to extract {archive} with {tool_name}: {exc}"
        ) from exc


def fetch_anomaly_shapenet(
    cold_dir: Path | None = None,
    *,
    force: bool = False,
    extract: bool = True,
    timeout: float = 60.0,
) -> Path:
    """Download and optionally extract the archive; return the dataset directory."""
    extractor = find_extractor()
    if extractor is None:
        raise AnomalyShapeNetFetchError(
            "Neither `unar` nor `7z` is installed; refusing to download the 3.8 GB archive."
        )

    destination = dataset_dir(cold_dir)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / ARCHIVE_NAME
    has_archive = archive.is_file() and archive.stat().st_size == EXPECTED_SIZE_BYTES
    if force or not has_archive:
        print(f"Downloading {ARCHIVE_URL} -> {archive} (~3.82 GB)...")
        _download_archive(ARCHIVE_URL, archive, timeout=timeout)
        if archive.stat().st_size != EXPECTED_SIZE_BYTES:
            raise AnomalyShapeNetFetchError(
                f"Archive size {archive.stat().st_size} != expected {EXPECTED_SIZE_BYTES} bytes"
            )
    else:
        print(f"Archive already present at {archive} (skipping download).")

    if extract:
        extracted = destination / "extracted"
        print(f"Extracting {archive} -> {extracted} with {extractor[0]}...")
        _extract_archive(extractor[0], extractor[1], archive, extracted)
    return destination


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cold-dir",
        type=Path,
        default=None,
        help="Override cold storage root (default: SIM2EDGE_COLD_DIR).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download the archive.")
    parser.add_argument("--no-extract", action="store_true", help="Download only; do not extract.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report extractor and paths without downloading or extracting anything.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    destination = dataset_dir(args.cold_dir)
    archive = destination / ARCHIVE_NAME
    extractor = find_extractor()
    if args.check:
        print(f"destination={destination}")
        print(f"archive={archive}")
        print(f"expected_size_bytes={EXPECTED_SIZE_BYTES}")
        print(f"extractor={extractor[0] if extractor else 'missing'}")
        return 0 if extractor is not None else 1

    try:
        fetch_anomaly_shapenet(
            args.cold_dir,
            force=args.force,
            extract=not args.no_extract,
        )
    except AnomalyShapeNetFetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Anomaly-ShapeNet ready under {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
