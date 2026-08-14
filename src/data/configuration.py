"""Explicit dataset-source configuration loading.

Training configurations name one dataset configuration file.  That file owns
the imported source and every source-specific sampling parameter.  Shared
training, model, and batching code never restates those parameters.
"""

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def load_data_source_configuration(
    reference: str | Path,
) -> dict[str, object]:
    """Load one complete source definition without injecting defaults."""

    path = Path(reference)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return dict(json.loads(path.read_text()))


__all__ = [
    "load_data_source_configuration",
]
