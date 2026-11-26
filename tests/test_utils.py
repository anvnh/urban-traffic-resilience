"""Unit tests for shared utility modules."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pytest

from urban_resilience.utils import (
    configure_logging,
    ensure_directory,
    find_project_root,
    resolve_project_path,
    set_global_seed,
)


def test_find_project_root_discovers_pyproject(tmp_path: Path) -> None:
    """find_project_root should walk upward to the directory containing pyproject.toml."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)

    assert find_project_root(nested) == tmp_path.resolve()


def test_find_project_root_missing_raises(tmp_path: Path) -> None:
    """find_project_root should raise FileNotFoundError when pyproject.toml is absent."""
    isolated = tmp_path / "no_project"
    isolated.mkdir()

    with pytest.raises(FileNotFoundError, match="pyproject.toml"):
        find_project_root(isolated)


def test_resolve_project_path_handles_relative_and_absolute(tmp_path: Path) -> None:
    """Relative paths resolve against project_root; absolute paths remain normalized."""
    abs_path = (tmp_path / "external" / "file.txt").resolve()

    assert resolve_project_path("data/raw", tmp_path) == (tmp_path / "data" / "raw").resolve()
    assert resolve_project_path(abs_path, tmp_path) == abs_path


def test_ensure_directory_creates_nested_dir(tmp_path: Path) -> None:
    """ensure_directory should create missing nested directories."""
    target = tmp_path / "x" / "y"
    result = ensure_directory(target)

    assert result == target
    assert target.is_dir()


def test_configure_logging_writes_to_file_and_rejects_invalid_level(tmp_path: Path) -> None:
    """configure_logging should accept valid levels and reject unknown ones."""
    log_file = tmp_path / "logs" / "app.log"
    pkg_logger = configure_logging(level="debug", log_file=log_file)

    pkg_logger.info("Phase 01 logging smoke check")
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert log_file.is_file()
    assert "Phase 01 logging smoke check" in log_file.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid logging level"):
        configure_logging(level="TRACE")


def test_set_global_seed_produces_reproducible_draws() -> None:
    """set_global_seed should produce identical random and NumPy sequences for equal seeds."""
    set_global_seed(42)
    py_first = [random.random() for _ in range(3)]
    np_first = np.random.rand(3)

    set_global_seed(42)
    py_second = [random.random() for _ in range(3)]
    np_second = np.random.rand(3)

    assert py_first == py_second
    assert np.allclose(np_first, np_second)


@pytest.mark.parametrize("bad_seed", [-1, True])
def test_set_global_seed_rejects_invalid_values(bad_seed: int | bool) -> None:
    """set_global_seed should reject negative integers and booleans."""
    with pytest.raises(ValueError, match="non-negative integer"):
        set_global_seed(bad_seed)
