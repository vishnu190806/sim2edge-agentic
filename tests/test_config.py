"""Tests for storage-path validation in sim2edge.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from sim2edge.config import Settings, _default_cold_dir, validate_hot_path


def test_default_cold_dir_is_linux_btrfs_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SIM2EDGE_COLD_DIR", raising=False)
    monkeypatch.delenv("SIM2EDGE_HOT_DIR", raising=False)
    monkeypatch.delenv("SIM2EDGE_SQLITE_PATH", raising=False)
    monkeypatch.delenv("SIM2EDGE_QDRANT_PATH", raising=False)

    expected = tmp_path / ".cache" / "sim2edge_cold"
    assert _default_cold_dir() == expected
    assert Settings().cold_dir == expected.resolve()


def test_settings_accepts_native_linux_hot_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hot = tmp_path / "hot"
    cold = tmp_path / "cold"
    monkeypatch.setenv("SIM2EDGE_HOT_DIR", str(hot))
    monkeypatch.setenv("SIM2EDGE_COLD_DIR", str(cold))
    monkeypatch.delenv("SIM2EDGE_SQLITE_PATH", raising=False)
    monkeypatch.delenv("SIM2EDGE_QDRANT_PATH", raising=False)

    settings = Settings()

    assert settings.hot_dir == hot.resolve()
    assert settings.sqlite_path == (hot / "sim2edge.db").resolve()
    assert settings.qdrant_path == (hot / "qdrant").resolve()
    assert settings.cold_dir == cold.resolve()


def test_settings_allows_overridden_cold_path(tmp_path: Path) -> None:
    settings = Settings(
        hot_dir=tmp_path / "hot",
        cold_dir=tmp_path / "cold_override",
    )

    assert settings.cold_dir == (tmp_path / "cold_override").resolve()


@pytest.mark.parametrize("field", ["hot_dir", "sqlite_path", "qdrant_path"])
@pytest.mark.parametrize("forbidden_root", ["/mnt/win", "/mnt/win_data"])
def test_settings_rejects_hot_paths_under_ntfs_roots(
    tmp_path: Path, field: str, forbidden_root: str
) -> None:
    kwargs: dict[str, Path] = {"hot_dir": tmp_path / "hot"}
    kwargs[field] = Path(forbidden_root) / "sim2edge_hot"

    with pytest.raises(ValueError, match=forbidden_root):
        Settings(**kwargs)


def test_settings_rejects_env_hot_dir_under_mnt_win(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIM2EDGE_HOT_DIR", "/mnt/win/sim2edge_hot")
    monkeypatch.delenv("SIM2EDGE_SQLITE_PATH", raising=False)
    monkeypatch.delenv("SIM2EDGE_QDRANT_PATH", raising=False)

    with pytest.raises(ValueError, match="/mnt/win"):
        Settings()


def test_validate_hot_path_rejects_sqlite_and_qdrant_paths_on_ntfs() -> None:
    with pytest.raises(ValueError, match="/mnt/win_data"):
        validate_hot_path(Path("/mnt/win_data/checkpoints.sqlite"))
    with pytest.raises(ValueError, match="/mnt/win"):
        validate_hot_path(Path("/mnt/win/qdrant/storage"))


def test_validate_hot_path_rejects_synthetic_ntfs_mount(tmp_path: Path) -> None:
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "36 1 8:3 / /mnt/win rw,relatime - ntfs3 /dev/nvme0n1p3 rw\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="/mnt/win"):
        validate_hot_path(Path("/mnt/win/sim2edge/hot.db"), mountinfo_path=mountinfo)

    safe = tmp_path / "hot"
    assert validate_hot_path(safe, mountinfo_path=mountinfo) == safe.resolve()
