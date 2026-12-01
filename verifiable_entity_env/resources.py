"""Locate repository data both from a checkout and a standard wheel install."""

import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parent.parent
INSTALLED_ROOT = Path(sys.prefix) / "share" / "verifiable_entity_env"


def resolve_resource(relative_path: str | Path) -> Path:
    """Resolve one bundled resource without depending on the current directory."""
    relative = Path(relative_path)
    if relative.is_absolute():
        return relative
    source_path = SOURCE_ROOT / relative
    if source_path.is_file():
        return source_path
    installed_path = INSTALLED_ROOT / relative
    if installed_path.is_file():
        return installed_path
    return source_path
