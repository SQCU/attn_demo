"""Explicit dataset-source configuration loading.

Training configurations name one dataset configuration file.  That file owns
the imported source and every source-specific sampling parameter.  Shared
training, model, and batching code never restates those parameters.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class RejectionFamilyConfiguration:
    """Declared sampling ranges of the publication rejection family.

    Each weight is a closed interval (a fixed configured number arrives
    as equal bounds); ``budget_bounds`` is ``None`` when the
    configuration declares ``"budget": null`` (no budget).  The seed
    drives the per-document parameter draws and the tiebreak stream in
    ``src.data.ztc_publication``.
    """

    sampling_seed: int
    w_own_bounds: tuple[float, float]
    w_sibling_deviation_bounds: tuple[float, float]
    w_concentration_bounds: tuple[float, float]
    budget_bounds: tuple[int, int] | None


def _weight_bounds(value: object, name: str) -> tuple[float, float]:
    if isinstance(value, Mapping):
        low = float(value["minimum"])
        high = float(value["maximum"])
    else:
        low = high = float(value)
    if high < low:
        raise ValueError(
            f"rejection_family {name} maximum is below its minimum"
        )
    return low, high


def parse_rejection_family(
    section: object,
) -> RejectionFamilyConfiguration:
    """Parse one required ``rejection_family`` configuration section.

    No hidden defaults: every key is required indexing (a missing key
    raises ``KeyError``), and an absent section is the caller's load
    error.
    """

    values = section if isinstance(section, Mapping) else vars(section)
    budget = values["budget"]
    if budget is None:
        budget_bounds = None
    else:
        if isinstance(budget, Mapping):
            low = int(budget["minimum"])
            high = int(budget["maximum"])
        else:
            low = high = int(budget)
        if low < 0 or high < low:
            raise ValueError(
                "rejection_family budget bounds must be non-negative "
                "and ordered"
            )
        budget_bounds = (low, high)
    return RejectionFamilyConfiguration(
        sampling_seed=int(values["sampling_seed"]),
        w_own_bounds=_weight_bounds(values["w_own"], "w_own"),
        w_sibling_deviation_bounds=_weight_bounds(
            values["w_sibling_deviation"], "w_sibling_deviation"
        ),
        w_concentration_bounds=_weight_bounds(
            values["w_concentration"], "w_concentration"
        ),
        budget_bounds=budget_bounds,
    )


def load_data_source_configuration(
    reference: str | Path,
) -> dict[str, object]:
    """Load one complete source definition without injecting defaults."""

    path = Path(reference)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return dict(json.loads(path.read_text()))


__all__ = [
    "RejectionFamilyConfiguration",
    "load_data_source_configuration",
    "parse_rejection_family",
]
