"""Configuration-time resolution of one task-basis source binding.

CLEANUP NOTE (2026-08-26): this registry is the single remaining place a
task-basis name selects source-specific functionals.  It replaces the ten
``match basis: case AudioChirpletConfig() / HaarTaskBasisConfig()``
statements that the arbitrary-support-rank unification left across
``src/data/task_basis_autoencoding.py`` (deleted),
``codec/task_basis_evaluation.py``, and
``codec/task_basis_evaluation_operations.py`` (deleted), and it replaces the
basis config that used to ride on the shared ``TaskBasisSpectralTokenizer``.
Resolution happens once, from the already-declared ``task_basis["name"]``
configuration value, before any lowering or execution — the same
pre-execution closure that selects analysis and synthesis functionals.  A
new chirplet-consuming field kind (motion, pulse-echo azimuth/elevation
slow/fast scans, ...) registers one entry here and edits no shared train,
model, or evaluation code.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

from codec.audio_chirplet_evaluation import (
    audio_chirplet_evaluation_context,
    audio_chirplet_secondary_relation,
    consume_audio_chirplet_artifacts,
    interpret_audio_chirplet_output,
    model_free_audio_chirplet_relation,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    consume_haar_task_basis_artifacts,
    haar_task_basis_evaluation_context,
    haar_task_basis_secondary_relation,
    interpret_haar_task_basis_output,
    model_free_haar_task_basis_relation,
    publish_haar_task_basis_evaluation_artifacts,
)
from src.data.audio_chirplet_autoencoding import (
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
    prepare_audio_chirplet_autoencoding,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import audio_chirplet_config_from_mapping
from src.data.haar_task_basis import (
    haar_task_basis_config_from_mapping,
    haar_task_basis_source_metrics,
    haar_task_metric_relation,
    open_haar_task_basis_source,
    prepare_haar_task_basis_autoencoding,
    sample_haar_task_basis_source,
)
from src.data.task_basis_source_binding import TaskBasisSourceBinding


AUDIO_CHIRPLET_BASIS_NAME = "complete_complex_audio_chirplet_frame_v1"
HAAR_TASK_BASIS_NAME = "orthonormal_haar_2d_v1"


def _audio_chirplet_binding(
    task_basis: Mapping[str, object],
) -> TaskBasisSourceBinding:
    basis = audio_chirplet_config_from_mapping(task_basis["audio_chirplet"])

    def prepare_autoencoding(
        source,
        model_configuration,
        source_configuration,
        device,
        sample_ids,
        policy,
    ):
        return prepare_audio_chirplet_autoencoding(
            source,
            basis,
            model_configuration,
            source_configuration,
            device,
            sample_ids,
            policy,
        )

    return TaskBasisSourceBinding(
        basis_name=AUDIO_CHIRPLET_BASIS_NAME,
        basis=basis,
        open_source=open_audio_chirplet_source,
        sample_source=sample_audio_chirplet_source,
        prepare_autoencoding=prepare_autoencoding,
        source_metrics=audio_chirplet_source_metrics,
        task_metric_relation=partial(audio_chirplet_task_metric_relation, basis),
        evaluation_context=audio_chirplet_evaluation_context,
        model_free_relation=partial(model_free_audio_chirplet_relation, basis),
        interpret_output=interpret_audio_chirplet_output,
        secondary_relation=audio_chirplet_secondary_relation,
        publish_artifacts=publish_audio_chirplet_evaluation_artifacts,
        consume_artifacts=consume_audio_chirplet_artifacts,
    )


def _haar_task_basis_binding(
    task_basis: Mapping[str, object],
) -> TaskBasisSourceBinding:
    basis = haar_task_basis_config_from_mapping(task_basis["image_haar"])

    def sample_source(source, source_configuration, device, sample_ids):
        return sample_haar_task_basis_source(source, sample_ids)

    def prepare_autoencoding(
        source,
        model_configuration,
        source_configuration,
        device,
        sample_ids,
        policy,
    ):
        return prepare_haar_task_basis_autoencoding(
            source,
            basis,
            model_configuration,
            device,
            sample_ids,
            policy,
        )

    return TaskBasisSourceBinding(
        basis_name=HAAR_TASK_BASIS_NAME,
        basis=basis,
        open_source=open_haar_task_basis_source,
        sample_source=sample_source,
        prepare_autoencoding=prepare_autoencoding,
        source_metrics=haar_task_basis_source_metrics,
        task_metric_relation=haar_task_metric_relation,
        evaluation_context=partial(haar_task_basis_evaluation_context, basis),
        model_free_relation=model_free_haar_task_basis_relation,
        interpret_output=interpret_haar_task_basis_output,
        secondary_relation=haar_task_basis_secondary_relation,
        publish_artifacts=publish_haar_task_basis_evaluation_artifacts,
        consume_artifacts=consume_haar_task_basis_artifacts,
    )


TASK_BASIS_SOURCE_BINDINGS = {
    AUDIO_CHIRPLET_BASIS_NAME: _audio_chirplet_binding,
    HAAR_TASK_BASIS_NAME: _haar_task_basis_binding,
}


def resolve_task_basis_source_binding(
    task_basis: Mapping[str, object],
) -> TaskBasisSourceBinding:
    """Resolve the one declared source binding before execution."""

    name = str(task_basis["name"])
    match TASK_BASIS_SOURCE_BINDINGS.get(name):
        case None:
            raise TypeError(f"unsupported task basis {name!r}")
        case constructor:
            return constructor(task_basis)


__all__ = [
    "AUDIO_CHIRPLET_BASIS_NAME",
    "HAAR_TASK_BASIS_NAME",
    "TASK_BASIS_SOURCE_BINDINGS",
    "resolve_task_basis_source_binding",
]
