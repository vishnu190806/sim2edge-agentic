"""Download the pinned official MuJoCo Menagerie UR5e assets into cold storage.

The fetcher only needs the Python standard library, skips already-populated files,
and writes each download atomically so interrupted runs can be resumed safely.
Meshes are deliberately stored outside the git repository under
``<SIM2EDGE_COLD_DIR>/assets/ur5e/``.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MENAGERIE_COMMIT = "fb36886b3023db08c198264e1e9956ab202c3e3b"
UPSTREAM_BASE = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    f"{MENAGERIE_COMMIT}/universal_robots_ur5e/"
)

UR5E_OBJ_FILES: tuple[str, ...] = (
    "base_0.obj",
    "base_1.obj",
    "forearm_0.obj",
    "forearm_1.obj",
    "forearm_2.obj",
    "forearm_3.obj",
    "shoulder_0.obj",
    "shoulder_1.obj",
    "shoulder_2.obj",
    "upperarm_0.obj",
    "upperarm_1.obj",
    "upperarm_2.obj",
    "upperarm_3.obj",
    "wrist1_0.obj",
    "wrist1_1.obj",
    "wrist1_2.obj",
    "wrist2_0.obj",
    "wrist2_1.obj",
    "wrist2_2.obj",
    "wrist3.obj",
)

# Relative destination path -> upstream path.
ASSET_MANIFEST: dict[str, str] = {
    "ur5e.xml": "ur5e.xml",
    "LICENSE": "LICENSE",
    **{f"assets/{name}": f"assets/{name}" for name in UR5E_OBJ_FILES},
}


class AssetFetchError(RuntimeError):
    """Raised when an upstream UR5e asset cannot be downloaded."""


def default_cold_dir() -> Path:
    """Return ``SIM2EDGE_COLD_DIR`` or the Linux Btrfs cache default."""
    override = os.environ.get("SIM2EDGE_COLD_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "sim2edge_cold"


def ur5e_asset_dir(cold_dir: Path | None = None) -> Path:
    """Return the canonical UR5e asset directory inside cold storage."""
    root = (cold_dir or default_cold_dir()).expanduser()
    return root / "assets" / "ur5e"


def _download_file(url: str, destination: Path, *, timeout: float = 60.0) -> None:
    """Download one URL atomically to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "sim2edge-fetch-assets/0.1"})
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
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
                except BaseException:
                    handle.close()
                    temp_path.unlink(missing_ok=True)
                    raise
    except Exception as exc:  # urllib raises several network-specific exceptions.
        raise AssetFetchError(f"Failed to download {url}: {exc}") from exc

    if temp_path.stat().st_size == 0:
        temp_path.unlink(missing_ok=True)
        raise AssetFetchError(f"Downloaded empty asset from {url}")
    temp_path.replace(destination)


def fetch_ur5e(
    cold_dir: Path | None = None,
    *,
    force: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Fetch pinned UR5e XML, license, and OBJ meshes into cold storage.

    Files that already exist with non-zero size are skipped unless ``force`` is
    True. Returns the destination directory ``<cold_dir>/assets/ur5e``.
    """
    destination_dir = ur5e_asset_dir(cold_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    for relative_path, upstream_path in ASSET_MANIFEST.items():
        destination = destination_dir / relative_path
        if not force and destination.is_file() and destination.stat().st_size > 0:
            skipped += 1
            continue
        _download_file(
            f"{UPSTREAM_BASE}{upstream_path}",
            destination,
            timeout=timeout,
        )
        downloaded += 1

    print(
        f"UR5e assets ready at {destination_dir} "
        f"(downloaded={downloaded}, skipped={skipped})"
    )
    return destination_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cold-dir",
        type=Path,
        default=None,
        help="Override cold storage root (default: SIM2EDGE_COLD_DIR or ~/.cache/sim2edge_cold).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even when non-empty copies already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        fetch_ur5e(args.cold_dir, force=args.force)
    except AssetFetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
