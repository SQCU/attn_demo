"""EDM-style analytic preconditioning for span-frame coefficient rows.

Per-(table-class, scale) population standard deviations, measured by a
committed script on a declared corpus, act as the loss/embedding stalk
metric: rows are normalized to unit variance before the embedding slot
(c_in = 1/sigma) and denormalized after unembedding (c_out = sigma), so
the unweighted reconstruction functional in normalized space carries a
uniform effective weight across classes and scales (REFERENCE: Karras
et al., EDM, arXiv:2206.00364, preconditioning; EDM2, arXiv:2312.02696,
magnitude control).  This is the no-noise degenerate case: c_skip = 0,
no noise level, both scalings at the data boundary, never inside the
network.

The document-RMS metric of the epsilon/ZTC support machinery is a
different object with a different role (content-adaptive support
semantics) and is unchanged by this module.  Training losses are
evaluated in normalized coordinates; the strict evaluation battery is
evaluated in raw signal coordinates after export denormalization, so
the Parseval identity remains the reporting ledger.

Sigma tables are MEASURED artifacts scoped to their corpus and retire
with it.  The scale key for approximation bands is the FORCED sentinel
-1 of `span_frame_model_packets`.
"""

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

import torch


def _shared(name):
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name,
        _Path(__file__).resolve().parent / (name + ".py"),
    )
    module = _ilu.module_from_spec(spec)
    _sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_model_packets = _shared("span_frame_model_packets")

APPROXIMATION_SCALE_ID = span_frame_model_packets.APPROXIMATION_SCALE_ID


def sigma_lookup(
    sigma_table: dict,
    class_id: int,
    scale_ids: torch.Tensor,
) -> torch.Tensor:
    """Gather per-row sigma for one class's rows from a sigma table.

    ``sigma_table`` maps class id to {scale id: sigma}.  Scales absent
    from the table fall back to the class's approximation entry when the
    scale is the sentinel, else to sigma 1.0 (identity metric), so an
    incomplete table degrades to unnormalized behavior rather than
    failing.
    """

    class_sigmas = sigma_table.get(class_id, {})
    values = [
        float(class_sigmas.get(int(scale), 1.0))
        for scale in scale_ids.tolist()
    ]
    return torch.tensor(values, dtype=torch.float64)


def normalize_rows(
    sigma_table: dict,
    class_id: int,
    scale_ids: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """c_in: divide each row by its (class, scale) sigma."""

    sigma = sigma_lookup(sigma_table, class_id, scale_ids)
    return rows / sigma[:, None]


def denormalize_rows(
    sigma_table: dict,
    class_id: int,
    scale_ids: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """c_out: multiply each row by its (class, scale) sigma."""

    sigma = sigma_lookup(sigma_table, class_id, scale_ids)
    return rows * sigma[:, None]
