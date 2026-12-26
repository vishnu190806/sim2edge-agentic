"""Runtime configuration and storage-path guardrails for Sim2Edge-Agentic."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Hard-coded defense-in-depth root even when the NTFS partition is not mounted.
FORBIDDEN_HOT_ROOTS: tuple[Path, ...] = (Path("/mnt/win_data"),)

_NTFS_FSTYPES = frozenset({"ntfs", "ntfs3", "fuseblk"})
_MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_hot_dir() -> Path:
    """Repo-local Btrfs directory for SQLite WAL DBs and Qdrant indexes."""
    return _PROJECT_ROOT / ".local_data"


def _default_cold_dir() -> Path:
    """Prefer the NTFS data partition for cold artifacts, else Linux cache."""
    if Path("/mnt/win_data").is_dir():
        return Path("/mnt/win_data/sim2edge_cold")
    return Path.home() / ".cache" / "sim2edge_cold"


def _decode_mount_path(raw: str) -> Path:
    """Decode octal escapes used in /proc mount tables."""
    return Path(
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _ntfs_mount_points(mountinfo_path: Path = _MOUNTINFO_PATH) -> tuple[Path, ...]:
    """Return mount points backed by NTFS (including ntfs-3g fuseblk)."""
    try:
        lines = mountinfo_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()

    mounts: list[Path] = []
    for line in lines:
        left, separator, right = line.partition(" - ")
        if not separator:
            continue
        left_fields = left.split()
        right_fields = right.split()
        if len(left_fields) < 5 or len(right_fields) < 2:
            continue
        if right_fields[0].lower() in _NTFS_FSTYPES:
            mounts.append(_decode_mount_path(left_fields[4]))
    return tuple(mounts)


def forbidden_hot_roots(mountinfo_path: Path = _MOUNTINFO_PATH) -> tuple[Path, ...]:
    """Return all filesystem roots that must never hold hot SQLite/Qdrant state."""
    roots = [root.resolve(strict=False) for root in FORBIDDEN_HOT_ROOTS]
    roots.extend(mount.resolve(strict=False) for mount in _ntfs_mount_points(mountinfo_path))

    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return tuple(unique)


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def validate_hot_path(path: Path | str, *, mountinfo_path: Path = _MOUNTINFO_PATH) -> Path:
    """Resolve ``path`` if safe for hot SQLite/Qdrant state, else raise ValueError."""
    resolved = Path(path).expanduser().resolve(strict=False)
    for root in forbidden_hot_roots(mountinfo_path):
        if _is_within(resolved, root):
            raise ValueError(
                f"Hot storage path {resolved} must not live under NTFS/forbidden root {root}; "
                "keep SQLite WAL databases and Qdrant indexes on local Linux Btrfs."
            )
    return resolved


class Settings(BaseSettings):
    """Environment-driven settings (``SIM2EDGE_HOT_DIR``, ``SIM2EDGE_COLD_DIR``)."""

    model_config = SettingsConfigDict(
        env_prefix="SIM2EDGE_",
        case_sensitive=False,
        extra="ignore",
    )

    hot_dir: Path = Field(default_factory=_default_hot_dir)
    cold_dir: Path = Field(default_factory=_default_cold_dir)
    sqlite_path: Path | None = None
    qdrant_path: Path | None = None

    @model_validator(mode="after")
    def _validate_storage(self) -> Settings:
        self.hot_dir = validate_hot_path(self.hot_dir)
        sqlite_path = self.sqlite_path or (self.hot_dir / "sim2edge.db")
        qdrant_path = self.qdrant_path or (self.hot_dir / "qdrant")
        self.sqlite_path = validate_hot_path(sqlite_path)
        self.qdrant_path = validate_hot_path(qdrant_path)
        self.cold_dir = self.cold_dir.expanduser().resolve(strict=False)
        return self
