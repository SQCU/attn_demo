"""Shared sparse-coefficient synthesis from authored document scenes."""

from .analytic_sparse_haar import PackedSparseHaarWorkspace
from .analytic_sparse_haar_triton import execute_sparse_haar_production
from .sparse_document_scene import SparseCoefficientSynthesisRequest


def synthesize_sparse_document_coefficients(
    request: SparseCoefficientSynthesisRequest,
    workspace: PackedSparseHaarWorkspace,
) -> None:
    """Publish one ancestor-closed Haar/ZTC tree into ``workspace``.

    Source renderers author scene operands; this is the sole adapter from that
    scene boundary to the shared sparse Haar functional. Image depth remains a
    tensor query and never selects a source renderer or viewer.
    """

    geometry = request.geometry
    program = request.scene.program
    execute_sparse_haar_production(
        geometry.image_sizes,
        geometry.levels,
        geometry.analysis_relative_epsilon,
        program.document_kind_ids,
        program.document_producer_ids,
        program.producer_document_ids,
        program.producer_document_counts,
        request.scene.coefficient_functionals,
        request.scene.text_coefficient_functionals,
        program.document_artifact_ids,
        program.document_float_values,
        program.document_float_offsets,
        program.document_integer_values,
        program.document_integer_offsets,
        program.artifact_float_values,
        program.artifact_integer_values,
        program.kind_artifact_descriptors,
        workspace,
        maximum_scale_count=geometry.maximum_scale_count,
        maximum_morton_bit_count=geometry.maximum_morton_bit_count,
        maximum_root_row_count=geometry.maximum_root_row_count,
        channels=geometry.channels,
        cells_per_brick=geometry.cells_per_brick,
    )


__all__ = ["synthesize_sparse_document_coefficients"]
