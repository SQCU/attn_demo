#!/usr/bin/env python3
"""Execute the public sparse data ABI at exact billion-square geometry."""

import json
import math
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.coefficients import CoefficientLayout  # noqa: E402
from src.data.image_serialization import (  # noqa: E402
    ImageCoefficientSerialization,
)
from src.data.sparse_multilod_autoencoding import (  # noqa: E402
    prepare_sparse_multilod_documents,
)
from src.data.sparse_topological_coefficients import (  # noqa: E402
    SparseCoefficientQuery,
    SparseCoefficientTile,
    analyze_sparse_topological_coefficient_batch,
)


EDGE = 1_000_000_000
LEVELS = 26
CELLS_PER_ROW = 16
MAXIMUM_TILE_CELLS = 8
MAXIMUM_TENSOR_ELEMENTS = 100_000


def _shape_elements(value: object) -> int | None:
    if isinstance(value, (tuple, list)) and all(
        isinstance(item, int) for item in value
    ):
        return math.prod(value)
    return None


class AllocationExtentGuard(TorchDispatchMode):
    """Reject capacity-shaped factories before allocation and audit outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.maximum_tensor_elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = {} if kwargs is None else kwargs
        name = str(func)
        shape_index = None
        if any(marker in name for marker in (
            "aten.empty.",
            "aten.zeros.",
            "aten.ones.",
            "aten.full.",
            "aten.empty_strided.",
        )):
            shape_index = 0
        elif any(marker in name for marker in (
            "aten.new_empty.",
            "aten.new_zeros.",
            "aten.new_ones.",
            "aten.new_full.",
        )):
            shape_index = 1
        if "aten.arange." in name:
            start = 0 if len(args) == 1 else args[0]
            stop = args[0] if len(args) == 1 else args[1]
            step = 1 if len(args) < 3 else args[2]
            requested = max(0, -(-(stop - start) // step))
            if requested > MAXIMUM_TENSOR_ELEMENTS:
                raise MemoryError(
                    f"capacity-shaped range requested by {name}: {requested}"
                )
        if shape_index is not None and len(args) > shape_index:
            requested = _shape_elements(args[shape_index])
            if requested is not None and requested > MAXIMUM_TENSOR_ELEMENTS:
                raise MemoryError(
                    f"capacity-shaped allocation requested by {name}: {requested}"
                )
        output = func(*args, **kwargs)
        pending = [output]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                elements = value.numel()
                self.maximum_tensor_elements = max(
                    self.maximum_tensor_elements,
                    elements,
                )
                if elements > MAXIMUM_TENSOR_ELEMENTS:
                    raise MemoryError(
                        f"capacity-shaped tensor emitted by {name}: {elements}"
                    )
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        return output


class SparseProceduralOracle:
    """Two explicit coefficients per scale, regardless of logical area."""

    def __init__(self) -> None:
        self.queries: list[SparseCoefficientQuery] = []

    def __call__(self, queries: tuple[SparseCoefficientQuery, ...]):
        for query in queries:
            if query.maximum_tile_cells != MAXIMUM_TILE_CELLS:
                raise RuntimeError(
                    "public analyzer changed the bounded query extent"
                )
            self.queries.append(query)
            ranks = torch.tensor(
                (0, query.cell_count - 1),
                dtype=torch.int64,
            )
            values = torch.zeros(
                2,
                query.values_per_cell,
                dtype=torch.float32,
            )
            values[0, 0] = float(query.scale + 1)
            values[1, -1] = -float(query.scale + 2)
            yield SparseCoefficientTile(
                document_index=query.document_index,
                scale=query.scale,
                morton_ranks=ranks,
                values=values,
            )


def main() -> None:
    layout = CoefficientLayout(
        height=EDGE,
        width=EDGE,
        channels=3,
        levels=LEVELS,
        cells_per_brick=CELLS_PER_ROW,
        transform="haar",
    )
    oracle = SparseProceduralOracle()
    allocation_guard = AllocationExtentGuard()
    with allocation_guard:
        documents = analyze_sparse_topological_coefficient_batch(
            oracle,
            layouts=(layout,),
            relative_epsilons=(0.01,),
            maximum_tile_cells=MAXIMUM_TILE_CELLS,
            references=(torch.zeros((), dtype=torch.float32),),
            source_parameters=({
                "kind": "billion-square-sparse-oracle"
            },),
        )
        document = documents[0]
        prepared = prepare_sparse_multilod_documents(
            (document,),
            serialization=ImageCoefficientSerialization(
                transform="haar",
                levels=None,
                cells_per_brick=CELLS_PER_ROW,
                ordering="scale_major_morton_minor",
                variable_depth=True,
            ),
            metadata_descriptor_width=16,
            scale_normalization_fractional_bits=12,
        )

    if len(oracle.queries) != LEVELS + 1:
        raise RuntimeError("oracle was not queried exactly once per scale")
    if any(
        query.height * query.width != query.cell_count
        for query in oracle.queries
    ):
        raise RuntimeError("scale query geometry is inconsistent")
    if any(
        query.maximum_tile_cells > MAXIMUM_TILE_CELLS
        for query in oracle.queries
    ):
        raise RuntimeError("a query extent escaped the bounded tile ABI")
    if document.row_count > 4 * (LEVELS + 1):
        raise RuntimeError("topology storage is not proportional to sparse support")
    partial_rows = sum(
        int(rows.valid_counts.lt(rows.values.shape[1]).sum())
        for rows in document.scales
    )
    if partial_rows == 0:
        raise RuntimeError("exact non-dyadic boundaries lost partial valid counts")
    if prepared.execution_coefficients.row_count != document.row_count:
        raise RuntimeError("public preparation expanded sparse coefficient rows")
    if allocation_guard.maximum_tensor_elements >= layout.coefficient_count:
        raise RuntimeError("an allocation scaled with dense coefficient capacity")

    print(json.dumps({
        "geometry": [EDGE, EDGE],
        "dense_pixel_count": EDGE * EDGE,
        "dense_coefficient_capacity": layout.coefficient_count,
        "scale_queries": len(oracle.queries),
        "maximum_requested_tile_cells": MAXIMUM_TILE_CELLS,
        "retained_rows": document.row_count,
        "partial_terminal_rows": partial_rows,
        "prepared_rows": prepared.execution_coefficients.row_count,
        "maximum_observed_tensor_elements": (
            allocation_guard.maximum_tensor_elements
        ),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
