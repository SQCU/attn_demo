"""Measure document-conditioning response through the production evaluator."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import load_task_basis_checkpoint, task_basis_checkpoint_policy
from codec.sit_task_basis_checkpoint_evaluation import open_task_basis_checkpoint_evaluation_session, evaluate_checkpoint_in_session
from src.artifact_publication import write_json_atomic

from codec.task_basis_experiment import resolve_pdf_runtime
from codec.task_basis_source_operations import prepare_task_basis_sources, pack_task_basis_sources
from src.data.header import (
    TaskBasisSource, prepare_coefficient_patches, pack_coefficient_patch_values,
    unpack_coefficient_patch_values, basis_geometry_selected_row_positions,
    PackedCoefficientPreconditioning, task_basis_autoembedding_packet,
)
from src.dnn.modules.task_basis_operations import (
    prepare_task_basis_document_encoding, decode_task_basis_geometry,
    execute_task_basis_autoembedding,
)


def measure_patch_correspondence(session):
    """Measure reversible packing and transmitted identities on real source rows."""
    observations = []
    for population, layout in zip(session.populations, session.layouts, strict=True):
        for coordinate in population.selection_coordinates:
            prepared = pack_task_basis_sources(prepare_task_basis_sources(
                (TaskBasisSource(population.member, population.source, population.plan),),
                (layout,), *coordinate,
                resolve_pdf_runtime(session.pdf_runtimes, coordinate.selection.pdf),
                session.device, maximum_rows_per_cover=session.physical_row_capacity,
                value_acquisition_byte_capacity=session.value_acquisition_byte_capacity,
                retain_terminal_source_form=False,
            ))
            packet = prepared.packed.encoder
            rows = packet.rows
            patches = prepare_coefficient_patches(
                rows.layout.document_ids, rows.layout.document_offsets,
                rows.layout.complete_row_positions, packet.content_layout.projection_family_ids,
                rows.layout.root_span_positions, rows.layout.refinement_stages,
                session.model.config.coefficients_per_patch,
            )
            packed = pack_coefficient_patch_values(
                rows.values, rows.layout.valid_counts, patches.row_patch_positions,
                patches.row_slots, patches.document_ids.shape[0], patches.coefficients_per_patch,
            )
            recovered = unpack_coefficient_patch_values(
                packed, rows.layout.valid_counts, patches.row_patch_positions,
                patches.row_slots, patches.coefficients_per_patch,
            )
            encoding = prepare_task_basis_document_encoding(
                session.model, prepared.packed, physical_row_capacity=session.physical_row_capacity,
            )
            decoded = decode_task_basis_geometry(session.model, encoding.document.metadata_tokens)
            documents, ordinals = basis_geometry_selected_row_positions(decoded)
            autoembedding = execute_task_basis_autoembedding(
                session.model,
                task_basis_autoembedding_packet(rows, PackedCoefficientPreconditioning(
                    population=packet.content_layout.population_sigma,
                    complete_row_sigma_positions=packet.content_layout.population_sigma_positions,
                )),
            )
            normalized_error = (
                autoembedding.normalized_output_values.double()
                - autoembedding.normalized_target_values.double()
            ).square().sum()
            observations.append({
                'source': population.member.name,
                'coefficient_rows': rows.values.shape[0],
                'neural_patches': patches.document_ids.shape[0],
                'coefficients_per_patch': patches.coefficients_per_patch,
                'packing_squared_error': (recovered.double() - rows.values.double()).square().sum().item(),
                'transmitted_selected_row_count': ordinals.shape[0],
                'selected_ordinal_distance': (ordinals - rows.layout.complete_row_positions).abs().sum().item(),
                'selected_document_distance': (documents - rows.layout.document_ids).abs().sum().item(),
                'production_autoembedding_normalized_mse': (
                    normalized_error / rows.layout.valid_counts.sum(dtype=torch.int64)
                ).item(),
            })
    return observations


class ConditioningObservations:
    def __init__(self, names):
        self.names = names
        self.records = []
        self.previous = {}
        self.arm = "normal"

    def observe(self, module, operands, output):
        name = self.names[id(module)]
        incoming = operands[0].detach().float()
        outgoing = output.detach().float()
        if name.endswith("backbone"):
            count = int(operands[3].item())
            incoming, outgoing = incoming[:count], outgoing[:count]
        if outgoing.shape[0] == 0:
            return
        previous = self.previous.get(name)
        record = {
            "arm": self.arm, "stage": name, "shape": list(outgoing.shape),
            "input_rms": incoming.square().mean().sqrt().item(),
            "output_rms": outgoing.square().mean().sqrt().item(),
            "output_row_variation_rms": outgoing.var(dim=0, correction=0).mean().sqrt().item(),
            "output_minimum": outgoing.amin().item(), "output_maximum": outgoing.amax().item(),
        }
        if previous is not None and previous.shape == outgoing.shape:
            record["previous_call_difference_rms"] = (outgoing - previous).square().mean().sqrt().item()
        self.records.append(record)
        self.previous[name] = outgoing.clone()


def erase_coefficients(module, operands):
    return (torch.zeros_like(operands[0]), *operands[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-suffix", default="conditioning")
    args = parser.parse_args()
    configuration = load_configuration(args.configuration).values
    checkpoint = load_task_basis_checkpoint(args.checkpoint.resolve(), task_basis_checkpoint_policy(configuration))
    session = open_task_basis_checkpoint_evaluation_session(checkpoint, configuration, device_name="cuda:0")
    model = session.model
    with torch.no_grad():
        correspondence = measure_patch_correspondence(session)
    write_json_atomic(args.output, {"checkpoint": str(args.checkpoint), "patch_correspondence": correspondence}, indent=2)
    stages = {name: module for name, module in model.named_modules() if name in (
        "encoder.coarsest_basis_row_embedding", "encoder.refined_basis_row_embedding",
        "encoder.backbone", "encoder.latent_projection", "decoder.latent_embedding",
        "decoder.backbone", "decoder.coarsest_basis_row_unembedding", "decoder.refined_basis_row_unembedding",
    )}
    observations = ConditioningObservations({id(module): name for name, module in stages.items()})
    handles = [module.register_forward_hook(observations.observe) for module in stages.values()]
    reports = {}
    for arm in ("normal", "erased"):
        observations.arm = arm
        observations.previous.clear()
        erasures = []
        if arm == "erased":
            erasures = [module.register_forward_pre_hook(erase_coefficients) for name, module in stages.items() if name.endswith("basis_row_embedding")]
        reports[arm] = str(evaluate_checkpoint_in_session(args.checkpoint.resolve(), checkpoint, session, output_suffix=args.output_suffix + "_" + arm, publish_artifacts=True).relative_to(ROOT))
        for handle in erasures:
            handle.remove()
    for handle in handles:
        handle.remove()
    write_json_atomic(args.output, {"checkpoint": str(args.checkpoint), "patch_correspondence": correspondence, "reports": reports, "observations": observations.records}, indent=2)


if __name__ == "__main__":
    main()
