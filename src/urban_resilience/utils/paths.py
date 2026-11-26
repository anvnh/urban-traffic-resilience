"""Project path discovery and filesystem helpers."""

from __future__ import annotations

from pathlib import Path


def find_project_root(start_path: Path | None = None) -> Path:
    """Locate the repository root directory by searching upward for ``pyproject.toml``.

    Parameters
    ----------
    start_path:
        Directory or file path from which to begin searching upward. Defaults to the
        current working directory.

    Returns
    -------
    Path
        Resolved path to the project root directory.

    Raises
    ------
    FileNotFoundError
        If ``pyproject.toml`` cannot be found in ``start_path`` or any ancestor directory.
    """
    origin = (start_path or Path.cwd()).resolve()
    search_dir = origin if origin.is_dir() else origin.parent

    for candidate in (search_dir, *search_dir.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate

    raise FileNotFoundError(
        f"Could not locate project root containing 'pyproject.toml' from '{origin}'."
    )


def resolve_project_path(path: str | Path, project_root: Path) -> Path:
    """Resolve a relative path against ``project_root`` or normalize an absolute path.

    Parameters
    ----------
    path:
        Relative or absolute filesystem path.
    project_root:
        Base project root directory used to resolve relative paths.

    Returns
    -------
    Path
        Normalized absolute path.
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (project_root / candidate).resolve()


def ensure_directory(path: Path) -> Path:
    """Create a directory (including missing parents) if it does not already exist.

    Parameters
    ----------
    path:
        Target directory path.

    Returns
    -------
    Path
        The ensured directory path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
