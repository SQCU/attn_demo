"""One functional binding record per configured task-basis source.

CLEANUP NOTE (2026-08-26, follow-up to the arbitrary-support-rank
unification commit fad2e4c4): that commit made the model, lowering, graph,
and header paths rank/temporal-generic, but left the *selection* layer as
ten separate ``match basis: case AudioChirpletConfig() / HaarTaskBasisConfig()``
statements spread over ``src/data/task_basis_autoencoding.py``,
``codec/task_basis_evaluation.py``, and
``codec/task_basis_evaluation_operations.py``, keyed off a source config
object stored on the shared ``TaskBasisSpectralTokenizer``.  Every new
chirplet-consuming field kind (motion, pulse-echo azimuth/elevation
slow/fast scans, ...) would have required editing all ten shared sites and
re-teaching the neural model what its source "is".

This record replaces all of that: configuration resolves ONE binding by the
already-declared ``task_basis["name"]`` before execution, and shared train
and evaluation code calls these functionals without ever inspecting a basis
config class.  The shared model no longer carries a basis object at all.
No sequence value, tensor rank, or config class reopens source selection
after resolution — matching the pre-execution configuration closure rule in
``docs/literal-metadata-coefficient-sequence-revision-plan.md``.

Every functional operates on the shared boundary types only
(``PreparedTaskBasisAutoencoding``, ``PackedBasisRows``, the task metric
table grammar).  A source module supplies its own implementations and may
close over its config; nothing here names a modality.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple


class TaskBasisSourceBinding(NamedTuple):
    """The complete functional surface one configured source exposes.

    ``basis`` is the source-owned configuration value.  It is carried for
    the source's own functionals and for checkpoint reproducibility; shared
    code must treat it as opaque and never dispatch on it.
    """

    basis_name: str
    basis: object
    # (model_configuration, dataset_configuration, source_configuration,
    #  device) -> source
    open_source: Callable
    # (source, source_configuration, device, sample_ids) -> sampled documents
    sample_source: Callable
    # (source, model_configuration, source_configuration, device,
    #  sample_ids, policy) -> PreparedTaskBasisAutoencoding
    prepare_autoencoding: Callable
    # (source,) -> Mapping[str, float | int]
    source_metrics: Callable
    # (prepared, reconstruction rows) -> TaskMetricRelation
    task_metric_relation: Callable
    # () -> Mapping[str, object] describing the named secondary
    # interpretation for evaluation reports
    evaluation_context: Callable
    # (source, source_configuration, device, source_identity)
    #  -> TaskBasisSecondaryRelation
    model_free_relation: Callable
    # (model_configuration, prepared, rows, complete_layout)
    #  -> source-owned interpretation value
    interpret_output: Callable
    # (interpretation,) -> TaskBasisSecondaryRelation | None
    secondary_relation: Callable
    # (device, prepared, rows, interpretation, relation, policy,
    #  representative_source_identities, presentation_configuration)
    #  -> arrival | None
    publish_artifacts: Callable
    # (arrival, output_directory) -> artifact receipt
    consume_artifacts: Callable


__all__ = ["TaskBasisSourceBinding"]
