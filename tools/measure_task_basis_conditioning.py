"""Observe input dependence through the production coefficient autoencoder.

Value interventions preserve metadata, support, ordering, preconditioning and weights.
Named normalization interventions omit only the final backbone normalization,
returning its actual final residual stream. No substitute embedding, attention,
decoder or synthesis implementation is used.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from collections.abc import Mapping
import ctypes
import hashlib
import math
from time import perf_counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import load_task_basis_checkpoint, task_basis_checkpoint_policy
from codec.sit_task_basis_checkpoint_evaluation import open_task_basis_checkpoint_evaluation_session
from codec.task_basis_experiment import resolve_pdf_runtime
from codec.task_basis_source_operations import (
    prepare_task_basis_sources, pack_task_basis_sources,
    task_basis_acquisition_workspace, materialize_task_basis_values,
    release_task_basis_acquisition_workspace_,
)
from src.artifact_publication import write_json_atomic
from src.data.header import (
    TaskBasisSource, live_scalar_mask, lower_task_basis_source_rows, select_nodes,
    basis_coefficient_row_squared_error,
    task_basis_population_normalized_document_error, task_basis_task_coordinate_span_values,
    task_basis_support_energy_span_objective,
    pack_coefficient_patch_values, unpack_coefficient_patch_values,
    basis_geometry_selected_row_positions, PackedCoefficientPreconditioning,
    task_basis_autoembedding_packet, pack_basis_encoder_packets,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
)
from src.dnn.modules.task_basis_operations import (
    prepare_task_basis_document_encoding, task_basis_document_execution_workspace,
    execute_packed_task_basis_forward, decode_task_basis_geometry, execute_task_basis_autoembedding,
    embed_task_basis_rows, unembed_task_basis_rows, task_basis_decoder_span_execution,
)


def _tensor_sha256(cpu: torch.Tensor) -> str:
    nbytes = cpu.numel() * cpu.element_size()
    return hashlib.sha256(ctypes.string_at(cpu.data_ptr(), nbytes) if nbytes else b"").hexdigest()


class ContextSensitivityObservation:
    """Bounded activation samples plus streaming full-byte identity receipts.

    At most sample_count coordinates are retained per invocation; full hidden
    states are transferred one at a time for hashing and immediately released.
    These transfers belong to evaluation and are not throughput measurements.
    """

    def __init__(self, sample_count):
        self.sample_count = sample_count
        self.reference = {}
        self.records = []
        self.ordinals = {}
        self.arm = 'reference'

    def begin(self, arm):
        self.arm = arm
        self.ordinals = {}

    def observe(self, stage, value):
        ordinal = self.ordinals.get(stage, 0)
        self.ordinals[stage] = ordinal + 1
        key = stage, ordinal
        cpu = value.detach().contiguous().cpu()
        digest = _tensor_sha256(cpu)
        flat = cpu.float().flatten()
        # A fixed sampling map makes raw RMS distance a pullback pseudometric.
        generator = torch.Generator().manual_seed(73471)
        if flat.numel() <= self.sample_count:
            positions = torch.arange(flat.numel())
        else:
            positions = torch.randint(flat.numel(), (self.sample_count,), generator=generator)
        sample = flat[positions].double()
        record = {'arm': self.arm, 'stage': stage, 'invocation': ordinal,
                  'shape': list(cpu.shape), 'scalar_count': cpu.numel(),
                  'sample_count': sample.numel(), 'sha256': digest,
                  'nonfinite_scalars': int((~torch.isfinite(flat)).sum()),
                  'full_squared_norm': float(torch.linalg.vector_norm(flat, dtype=torch.float64).square())}
        if self.arm == 'reference':
            self.reference[key] = (sample, digest, list(cpu.shape))
        else:
            previous, previous_digest, previous_shape = self.reference[key]
            record['same_shape'] = previous_shape == list(cpu.shape)
            record['bitwise_identical'] = previous_digest == digest
            delta = sample - previous
            energy = (sample.square().sum() + previous.square().sum()) / 2
            record.update(sample_difference_squared_norm=float(delta.square().sum()),
                          sample_pair_energy=float(energy),
                          sample_changed_coordinates=int((delta != 0).sum()))
        self.records.append(record)

    def input_hook(self, name):
        def hook(module, operands):
            self.observe(name + '.input', operands[0])
        return hook

    def output_hook(self, name):
        def hook(module, operands, output):
            self.observe(name + '.output', output)
        return hook


def _install_observers(model, observation):
    modules = [('encoder.coarsest_embedding', model.encoder.coarsest_basis_row_embedding),
               ('encoder.refined_embedding', model.encoder.refined_basis_row_embedding),
               ('encoder.metadata_embedding', model.encoder.metadata_embedding),
               ('decoder.metadata_embedding', model.decoder.metadata_embedding),
               ('encoder.latent_projection', model.encoder.latent_projection),
               ('decoder.latent_embedding', model.decoder.latent_embedding),
               ('decoder.coarsest_unembedding', model.decoder.coarsest_basis_row_unembedding),
               ('decoder.refined_unembedding', model.decoder.refined_basis_row_unembedding)]
    for name, backbone in [('encoder', model.encoder.backbone), ('decoder', model.decoder.backbone)]:
        modules.append((name + '.backbone', backbone))
        modules.extend((f'{name}.layer_{i}', layer) for i, layer in enumerate(backbone.layers))
    return [handle for name, module in modules for handle in (
        module.register_forward_pre_hook(observation.input_hook(name)),
        module.register_forward_hook(observation.output_hook(name)),
    )]


def _intervened_values(values, arm):
    match arm:
        case 'coefficient_negation':
            return -values
        case 'coefficient_double':
            return values * 2
        case 'coefficient_sign_scramble':
            generator = torch.Generator(device=values.device).manual_seed(91371)
            signs = torch.randint(2, values.shape, device=values.device, generator=generator) * 2 - 1
            return values * signs
        case 'coefficient_zero':
            return torch.zeros_like(values)
        case _:
            return values


def permute_latent_rows(module, operands):
    generator = torch.Generator(device=operands[0].device).manual_seed(37531)
    order = torch.randperm(operands[0].shape[0], device=operands[0].device, generator=generator)
    return (operands[0].index_select(0, order), *operands[1:])


class OutputNormalizationIntervention:
    """Retain one actual final residual until its backbone call returns."""

    def __init__(self, backbone):
        self.residual = None
        self.handles = (
            backbone.layers[-1].register_forward_hook(self.retain),
            backbone.register_forward_hook(self.return_residual, prepend=True),
        )

    def retain(self, module, operands, output):
        self.residual = output

    def return_residual(self, module, operands, output):
        residual, self.residual = self.residual, None
        return residual

    def remove(self):
        for handle in self.handles:
            handle.remove()


def summarize(reports, output):
    groups = {}
    reconstruction = []
    reconstruction_by_family = []
    for population in reports:
        for record in population['stages']:
            if record['arm'] == 'reference':
                continue
            key = record['stage'], record['arm']
            group = groups.setdefault(key, {'calls': 0, 'identical_calls': 0,
                'difference_squared_norm': 0., 'pair_energy': 0., 'sample_count': 0,
                'nonfinite_scalars': 0})
            group['calls'] += 1
            group['identical_calls'] += record['bitwise_identical']
            group['difference_squared_norm'] += record['sample_difference_squared_norm']
            group['pair_energy'] += record['sample_pair_energy']
            group['sample_count'] += record['sample_count']
            group['nonfinite_scalars'] += record['nonfinite_scalars']
        arms = {row['arm']: row['per_document'] for row in population['reconstruction']}
        reference = arms['reference']
        reference_families = population['reconstruction'][0]['per_projection_family']
        for arm_record in population['reconstruction']:
            for current, original in zip(arm_record['per_projection_family'], reference_families, strict=True):
                error, count = current['squared_error'], current['valid_scalars']
                energy = current['target_squared_norm']
                reconstruction_by_family.append({
                    'source_member': population['source_member'], 'arm': arm_record['arm'],
                    **current,
                    'coefficient_mse': error / count if count else None,
                    'zero_predictor_mse': energy / count if count else None,
                    'fraction_of_zero_predictor_error': error / energy if energy else None,
                    'reference_gain_over_this_arm': (error-original['squared_error'])/error if error else None,
                })
        for arm, documents in arms.items():
            error = sum(row['squared_error'] for row in documents)
            count = sum(row['valid_scalars'] for row in documents)
            target_energy = sum(row['target_squared_norm'] for row in documents)
            original_error = sum(row['squared_error'] for row in reference)
            reconstruction.append({'source_member': population['source_member'], 'arm': arm,
                'coefficient_mse': error/count, 'zero_predictor_mse': target_energy/count,
                'fraction_of_zero_predictor_error': error/target_energy if target_energy else None,
                'reference_gain_over_this_arm': (error-original_error)/error if error else None,
                'negated_target_mse': sum(row['error_against_negated_target'] for row in documents)/count,
                'documents_where_reference_is_no_better': sum(a['squared_error'] >= b['squared_error']
                    for a,b in zip(reference, documents, strict=True)),
                'document_count': len(documents),
                'per_document_reference_gain': [(b['squared_error']-a['squared_error'])/b['squared_error']
                    if b['squared_error'] else None for a,b in zip(reference, documents, strict=True)]})
    stage_summary = []
    for (stage, arm), group in groups.items():
        stage_summary.append({'stage': stage, 'arm': arm, **group,
            'sample_rms_distance': math.sqrt(group['difference_squared_norm']/group['sample_count'])
                if group['sample_count'] else None,
            'relative_response': math.sqrt(group['difference_squared_norm']/group['pair_energy'])
                if group['pair_energy'] else None})
    write_json_atomic(output/'summary.json', {
        'stages': stage_summary, 'reconstruction': reconstruction,
        'reconstruction_by_projection_family': reconstruction_by_family,
    }, indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    requested = [population for population in reports if 'requested_domain_correspondence' in population]
    if requested:
        positions = list(range(len(requested)))
        domains = [row['requested_domain_correspondence'] for row in requested]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
        axes[0].barh([p - .18 for p in positions], [row['complete_row_count'] for row in domains], .36,
                     label='Complete source domain', color='#8795a3')
        axes[0].barh([p + .18 for p in positions], [row['requested_row_count'] for row in domains], .36,
                     label='Constructed row request', color='#267dad')
        axes[0].set_xscale('log')
        axes[0].set_xlabel('Coefficient rows (log scale)')
        axes[0].set_yticks(positions, [row['source_member'] for row in requested], fontsize=8)
        axes[0].invert_yaxis()
        axes[0].legend(fontsize=8)
        memory = [row['additional_peak_allocated_bytes'] / 2**20 for row in domains]
        axes[1].barh(positions, memory, color='#267dad')
        axes[1].set_xlabel('Additional PyTorch allocation during requested lowering (MiB)')
        axes[1].set_xlim(0, max(memory) * 1.3)
        for position, value in zip(positions, memory):
            axes[1].text(value + .03, position, f'{value:.2f}', va='center', fontsize=8)
        fig.suptitle('Complete source domain versus explicit requested-row lowering\n'
                     'One complete case per source; not a training-throughput measurement', fontsize=11)
        fig.savefig(output/'requested-domain-lowering.png', dpi=150)
        plt.close(fig)
    if not stage_summary:
        return
    stages = ['selected_signal_coefficients', 'encoder.refined_embedding.input',
              'encoder.refined_embedding.output']
    stages += sorted({stage for stage, _ in groups if stage.startswith('encoder.layer_') and stage.endswith('.output')},
                     key=lambda stage: int(stage.split('_')[1].split('.')[0]))
    stages += ['encoder.latent_projection.output', 'decoder.latent_embedding.input',
               'decoder.latent_embedding.output']
    stages += sorted({stage for stage, _ in groups if stage.startswith('decoder.layer_') and stage.endswith('.output')},
                     key=lambda stage: int(stage.split('_')[1].split('.')[0]))
    stages += ['decoder.refined_unembedding.output', 'reconstructed_coefficients']
    arms = list(dict.fromkeys(row['arm'] for row in stage_summary))
    index = {(row['stage'], row['arm']): row for row in stage_summary}
    matrix = [[index[stage, arm]['relative_response'] or 0. for arm in arms] for stage in stages]
    fig, ax = plt.subplots(figsize=(11, 12), constrained_layout=True)
    im = ax.imshow([[math.log10(max(value, 1e-8)) for value in row] for row in matrix], aspect='auto', vmin=-8, vmax=.31, cmap='magma')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f'{value:.2g}', ha='center', va='center', fontsize=7,
                    color='white' if value < .01 else 'black')
    ax.set_xticks(range(len(arms)), [arm.replace('_', '\n') for arm in arms], fontsize=8)
    ax.set_yticks(range(len(stages)), stages, fontsize=8)
    ax.set_title('Does changing the input change the production output?\nRelative response; zero is sampled invariance. Full-byte equality is recorded separately.')
    fig.colorbar(im, ax=ax, label='log10 relative response (display floor 1e-8)')
    fig.savefig(output/'context-sensitivity.png', dpi=150)
    plt.close(fig)


def _requested_domain_correspondence(planned, complete, packet, device):
    """Observe explicit-request lowering against the existing selected relation."""

    source_positions = complete.prepared.serialized_input_row_positions.index_select(
        0, packet.content_layout.complete_row_storage_positions,
    )
    reference = select_nodes(
        complete, torch.unique(packet.rows.layout.refinement_node_positions, sorted=True),
    )
    torch.cuda.synchronize(device)
    baseline_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    requested = lower_task_basis_source_rows(planned, source_positions)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    extra_bytes = torch.cuda.max_memory_allocated(device) - baseline_bytes
    pairs = [
        ('source_row_identity', source_positions, source_positions.index_select(
            0, requested.prepared.serialized_input_row_positions,
        )),
    ]
    for name in (
        'addresses', 'root_span_positions', 'refinement_stages', 'valid_counts',
        'document_ids', 'document_offsets', 'document_maximum_refinement_stages',
    ):
        pairs.append((name, getattr(packet.rows.layout, name), getattr(requested.prepared.rows, name)))
    for name in (
        'node_root_span_positions', 'node_stages', 'parent_positions',
        'child_offsets', 'child_positions', 'edge_digit_values', 'edge_digit_offsets',
        'coefficient_node_positions', 'node_coefficient_offsets',
    ):
        pairs.append((name, getattr(reference.realized_topology.index, name), getattr(requested.topology.index, name)))
    return {
        'complete_row_count': complete.prepared.rows.addresses.shape[0],
        'requested_row_count': source_positions.shape[0],
        'realized_node_count': requested.topology.index.node_stages.shape[0],
        'lowering_seconds': elapsed,
        'additional_peak_allocated_bytes': extra_bytes,
        'relations': [{
            'name': name, 'reference_shape': list(left.shape), 'requested_shape': list(right.shape),
            'unequal_scalars': int((left != right).sum()) if left.shape == right.shape else None,
        } for name, left, right in pairs],
    }


def _tensor_product_storage(product):
    """Count each physical tensor storage once across immutable products."""

    storage = {}
    pending = [product]
    while pending:
        value = pending.pop()
        match value:
            case torch.Tensor():
                allocation = value.untyped_storage()
                storage[(str(value.device), allocation.data_ptr())] = allocation.nbytes()
            case tuple() | list():
                pending.extend(value)
            case Mapping():
                pending.extend(value.values())
    return storage


@torch.no_grad()
def measure(args):
    configuration = load_configuration(args.configuration).values
    checkpoint = load_task_basis_checkpoint(args.checkpoint, task_basis_checkpoint_policy(configuration))
    session = open_task_basis_checkpoint_evaluation_session(checkpoint, configuration, device_name='cuda:0')
    model = session.model
    model.load_state_dict(checkpoint.model_state, strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    source_packets = []
    for population, layout in zip(session.populations, session.layouts, strict=True):
        for coordinate in population.selection_coordinates:
            preparation_profile = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            ) if args.profile_preparation else nullcontext()
            with preparation_profile:
                prepared = pack_task_basis_sources(prepare_task_basis_sources(
                    (TaskBasisSource(population.member, population.source, population.plan),),
                    (layout,), *coordinate,
                    resolve_pdf_runtime(session.pdf_runtimes, coordinate.selection.pdf), session.device,
                    maximum_rows_per_cover=session.physical_row_capacity,
                    value_acquisition_byte_capacity=session.value_acquisition_byte_capacity,
                    retain_terminal_source_form=False,
                ))
            preparation_operations = []
            preparation_device_operations = []
            preparation_aggregation_seconds = 0.0
            if args.profile_preparation:
                aggregation_started = perf_counter()
                totals = {}
                for event in preparation_profile.profiler.kineto_results.events():
                    key = (str(event.device_type()), event.name())
                    total = totals.setdefault(key, [0, 0])
                    total[0] += 1
                    total[1] += event.end_ns() - event.start_ns()
                for (device_type, name), (calls, duration_ns) in totals.items():
                    if device_type == 'DeviceType.CPU':
                        preparation_operations.append({
                            'operation': name, 'calls': calls,
                            'cpu_microseconds': duration_ns / 1000,
                        })
                    else:
                        preparation_device_operations.append({
                            'device_type': device_type, 'operation': name,
                            'calls': calls, 'device_microseconds': duration_ns / 1000,
                        })
                preparation_aggregation_seconds = perf_counter() - aggregation_started
            del preparation_profile
            complete_storage = _tensor_product_storage(layout.complete)
            retained_storage = _tensor_product_storage(prepared)
            released_layout_bytes = sum(
                size for key, size in complete_storage.items() if key not in retained_storage
            )
            domain_correspondence = _requested_domain_correspondence(
                population.plan, layout.complete, prepared.packed.encoder, session.device,
            )
            torch.cuda.synchronize(session.device)
            metadata_allocated_before = torch.cuda.memory_allocated(session.device)
            torch.cuda.reset_peak_memory_stats(session.device)
            metadata_started = perf_counter()
            encoding = prepare_task_basis_document_encoding(
                model, prepared.packed)
            torch.cuda.synchronize(session.device)
            metadata_encoding_seconds = perf_counter() - metadata_started
            metadata_encoding_peak_bytes = (
                torch.cuda.max_memory_allocated(session.device) - metadata_allocated_before
            )
            workspace = task_basis_document_execution_workspace(
                model, encoding)
            acquisition = task_basis_acquisition_workspace(prepared)
            observation = ContextSensitivityObservation(args.sample_count)
            source_packet = prepared.packed.encoder
            for name, values in (
                ('source_metadata_img', source_packet.metadata_img.values),
                ('source_intrinsic_field', source_packet.intrinsic_sparsity.values),
                ('source_realized_field', source_packet.realized_sparsity.values),
                ('source_parent_relation', layout.complete.topology.index.parent_positions),
            ):
                observation.observe(name, values)
            relation = encoding.epsilon_ztc.relation
            for product_name, product in (
                ('censored_sequence', relation.sequence),
                ('candidate', relation.sequence.candidates),
                ('epsilon_target', relation.targets),
                ('rate_target', relation.targets.rate),
            ):
                for column, values in product._asdict().items():
                    if isinstance(values, torch.Tensor):
                        observation.observe(f'{product_name}_{column}', values)
            handles = _install_observers(model, observation)
            arm_metrics = []
            document_count = encoding.document.rows.layout.document_offsets.numel() - 1
            signal_offsets = encoding.document.rows.layout.document_offsets.cpu().tolist()
            token_offsets = encoding.document.metadata_tokens.document_token_offsets.cpu().tolist()
            natural_inputs = []
            for document, (start, stop) in enumerate(zip(signal_offsets, signal_offsets[1:])):
                values = encoding.document.rows.values[start:stop]
                live = live_scalar_mask(values, encoding.document.rows.layout.valid_counts[start:stop])
                signal = values[live].contiguous().cpu()
                tokens = encoding.document.metadata_tokens.token_ids[token_offsets[document]:token_offsets[document+1]].contiguous().cpu()
                natural_inputs.append({'document_ordinal': document,
                    'signal_scalar_count': signal.numel(),
                    'signal_sha256': _tensor_sha256(signal),
                    'signal_squared_norm': float(signal.double().square().sum()),
                    'metadata_token_count': tokens.numel(),
                    'metadata_sha256': _tensor_sha256(tokens)})
            for arm in ['reference', *args.interventions]:
                observation.begin(arm)
                rows = encoding.document.rows
                values = _intervened_values(rows.values, arm)
                observation.observe('selected_signal_coefficients', values[live_scalar_mask(values, rows.layout.valid_counts)])
                # The immutable prepared metadata and complete-row relation are
                # deliberately identical in all arms. Only value flow changes.
                variant = encoding._replace(document=encoding.document._replace(rows=rows._replace(values=values)))
                interventions = []
                if arm == 'latent_zero':
                    interventions.append(model.decoder.latent_embedding.register_forward_pre_hook(
                        lambda module, operands: (torch.zeros_like(operands[0]), *operands[1:]),
                        prepend=True))
                if arm == 'metadata_zero':
                    interventions.extend(module.register_forward_hook(
                        lambda module, operands, output: torch.zeros_like(output), prepend=True)
                        for module in (model.encoder.metadata_embedding, model.decoder.metadata_embedding))
                if arm == 'latent_row_permutation':
                    interventions.append(model.decoder.latent_embedding.register_forward_pre_hook(
                        permute_latent_rows, prepend=True))
                match arm:
                    case 'encoder_output_norm_bypass':
                        backbones = (model.encoder.backbone,)
                    case 'decoder_output_norm_bypass':
                        backbones = (model.decoder.backbone,)
                    case 'both_output_norm_bypass':
                        backbones = (model.encoder.backbone, model.decoder.backbone)
                    case _:
                        backbones = ()
                interventions.extend(OutputNormalizationIntervention(backbone) for backbone in backbones)
                family_count = REFINED_BASIS_ROW_PROJECTION_FAMILY_ID + 1
                sums = torch.zeros((document_count * family_count, 4), dtype=torch.float64, device=session.device)
                counts = torch.zeros(document_count * family_count, dtype=torch.int64, device=session.device)
                objective_metrics = []
                def terminal(output):
                    target = materialize_task_basis_values(prepared, acquisition, output.layout.complete_row_storage_positions)
                    aligned = task_basis_decoder_span_execution(target, output)
                    reconstructed = task_basis_task_coordinate_span_values(aligned)
                    with torch.enable_grad():
                        prediction = aligned.normalized_output_values.detach().requires_grad_()
                        objective = task_basis_population_normalized_document_error(
                            aligned._replace(normalized_output_values=prediction)
                        ).differentiable_normalized_mean_squared_error
                        (gradient,) = torch.autograd.grad(objective.sum(), prediction)
                        support_objective = task_basis_support_energy_span_objective(
                            aligned._replace(normalized_output_values=prediction),
                            output.patch_owners, variant.document.patches.document_ids,
                            configuration['model']['coefficient_support_energy'],
                        )
                        (support_gradient,) = torch.autograd.grad(support_objective.sum(), prediction)
                    objective_metrics.append({
                        'normalized_document_mse': objective.detach().cpu().tolist(),
                        'support_energy_document_objective': support_objective.detach().cpu().tolist(),
                        'support_energy_output_gradient_l2': float(torch.linalg.vector_norm(support_gradient.double())),
                        'support_energy_output_gradient_nonfinite_scalars': int((~torch.isfinite(support_gradient)).sum()),
                        'normalized_output_gradient_l2': float(torch.linalg.vector_norm(gradient.double())),
                        'normalized_output_gradient_nonfinite_scalars': int((~torch.isfinite(gradient)).sum()),
                    })
                    live = live_scalar_mask(reconstructed, output.layout.rows.valid_counts)
                    observation.observe('reconstructed_coefficients', reconstructed[live])
                    observation.observe('target_coefficients', target[live])
                    target = target.double()
                    reconstructed = reconstructed.double()
                    columns = torch.stack((
                        ((reconstructed-target).square()*live).sum(1),
                        (target.square()*live).sum(1),
                        (reconstructed.square()*live).sum(1),
                        ((reconstructed+target).square()*live).sum(1),
                    ), dim=1)
                    groups = output.layout.rows.document_ids * family_count + output.layout.projection_family_ids
                    sums.index_add_(0, groups, columns)
                    counts.index_add_(0, groups, output.layout.rows.valid_counts.to(torch.int64))
                execution = execute_packed_task_basis_forward(model, variant, workspace, terminal)
                for intervention in interventions:
                    intervention.remove()
                sums = sums.view(document_count, family_count, 4)
                counts = counts.view(document_count, family_count)
                family_sums, family_counts = sums.sum(0).cpu().tolist(), counts.sum(0).cpu().tolist()
                sums, counts = sums.sum(1), counts.sum(1)
                arm_metrics.append({'arm': arm, 'backbone_calls': execution.physical_backbone_call_count,
                    'shared_coefficient_objective': objective_metrics,
                    'per_projection_family': [{'projection_family_id': i, 'valid_scalars': n,
                        'squared_error': s[0], 'target_squared_norm': s[1],
                        'reconstruction_squared_norm': s[2], 'error_against_negated_target': s[3]}
                        for i, (n, s) in enumerate(zip(family_counts, family_sums, strict=True))],
                    'per_document': [{'document_ordinal': i, 'valid_scalars': n,
                        'squared_error': s[0], 'target_squared_norm': s[1],
                        'reconstruction_squared_norm': s[2], 'error_against_negated_target': s[3]}
                        for i, (n, s) in enumerate(zip(counts.cpu().tolist(), sums.cpu().tolist(), strict=True))]})
                print(population.member.name, arm, 'coefficient MSE', float(sums[:,0].sum()/counts.sum()), flush=True)
            for handle in handles:
                handle.remove()
            release_task_basis_acquisition_workspace_(acquisition)
            packet = prepared.packed.encoder
            source_packets.append(packet)
            patches = encoding.document.patches
            packed_values = pack_coefficient_patch_values(
                packet.rows.values, packet.rows.layout.valid_counts, patches.row_patch_positions,
                patches.row_slots, patches.document_ids.shape[0], patches.coefficients_per_patch)
            recovered = unpack_coefficient_patch_values(
                packed_values, packet.rows.layout.valid_counts, patches.row_patch_positions,
                patches.row_slots, patches.coefficients_per_patch)
            decoded = decode_task_basis_geometry(model, encoding.document.metadata_tokens)
            documents, ordinals = basis_geometry_selected_row_positions(decoded)
            affine = execute_task_basis_autoembedding(model, task_basis_autoembedding_packet(
                packet.rows, PackedCoefficientPreconditioning(
                    packet.content_layout.population_sigma, packet.content_layout.population_sigma_positions)))
            embedded = embed_task_basis_rows(model, packet.rows.values, packet.content_layout,
                patches, torch.arange(patches.document_ids.numel(), device=session.device))
            sequential = unembed_task_basis_rows(model, embedded, patches.projection_family_ids,
                packet.rows.layout.valid_counts.index_select(0, patches.row_offsets[:-1]) * patches.coefficients_per_patch,
                packet.rows.values.shape[1] * patches.coefficients_per_patch)
            sequential = unpack_coefficient_patch_values(sequential, packet.rows.layout.valid_counts,
                patches.row_patch_positions, patches.row_slots, patches.coefficients_per_patch)
            field_targets = packet.epsilon_ztc.targets
            correspondence = {
                'source_edge_count': packet.edge_count,
                'frontier_edge_count': packet.intrinsic_sparsity.values.shape[0],
                'intrinsic_frontier_target_squared_error': float((
                    packet.intrinsic_sparsity.values[:, 0].double()
                    - field_targets.log_critical_epsilon.double()).square().sum()),
                'realized_frontier_target_unequal_scalars': int((
                    (packet.realized_sparsity.values[:, 0] > 0)
                    != field_targets.rate.realized_present).sum()),
                'packing_squared_error': float((recovered.double()-packet.rows.values.double()).square().sum()),
                'transmitted_selected_row_count': ordinals.numel(),
                'selected_ordinal_distance': int((ordinals-packet.rows.layout.complete_row_positions).abs().sum()),
                'selected_document_distance': int((documents-packet.rows.layout.document_ids).abs().sum()),
                'production_autoembedding_normalized_mse': float(
                    basis_coefficient_row_squared_error(
                        affine.normalized_target_values, affine.normalized_output_values,
                        affine.packet.valid_counts).sum()
                    / affine.packet.valid_counts.sum(dtype=torch.int64)),
                'sequential_vs_composed_affine_normalized_mse': float(
                    basis_coefficient_row_squared_error(
                        affine.normalized_output_values, sequential,
                        affine.packet.valid_counts).sum()
                    / affine.packet.valid_counts.sum(dtype=torch.int64)),
                'sequential_vs_composed_affine_maximum_difference': float(
                    (sequential.double()-affine.normalized_output_values.double()).abs().max()),
            }
            reports.append({'source_member': population.member.name,
                'selection': str(coordinate),
                'preparation_operations': preparation_operations,
                'preparation_device_operations': preparation_device_operations,
                'preparation_aggregation_seconds': preparation_aggregation_seconds,
                'complete_layout_tensor_storage_bytes': sum(complete_storage.values()),
                'complete_layout_bytes_absent_from_prepared_product': released_layout_bytes,
                'document_count': document_count,
                'natural_inputs': natural_inputs,
                'source_identities': population.source_identities,
                'patch_and_metadata_correspondence': correspondence,
                'requested_domain_correspondence': domain_correspondence,
                'metadata_token_counts': encoding.document.metadata_tokens.document_token_offsets.diff().cpu().tolist(),
                'metadata_encoding_seconds': metadata_encoding_seconds,
                'metadata_encoding_additional_peak_bytes': metadata_encoding_peak_bytes,
                'geometry_token_counts': encoding.document.metadata_tokens.geometry_token_counts.cpu().tolist(),
                'selected_patch_counts': encoding.document.patches.document_offsets.diff().cpu().tolist(),
                'decoder_patch_counts': encoding.document.patches.document_offsets.diff().cpu().tolist(),
                'complete_row_counts': layout.complete.prepared.rows.document_offsets.diff().cpu().tolist(),
                'stages': observation.records, 'reconstruction': arm_metrics})
            write_json_atomic(args.output/'context-sensitivity.json', {
                'checkpoint': str(args.checkpoint), 'configuration': str(args.configuration),
                'sample_count_limit': args.sample_count, 'populations': reports}, indent=2)
            summarize(reports, args.output)

    # Observe the real heterogeneous packing path after source-wise execution.
    # These are the production packets, with their original coefficient keys.
    torch.cuda.synchronize(session.device)
    baseline = torch.cuda.memory_allocated(session.device)
    torch.cuda.reset_peak_memory_stats(session.device)
    started = perf_counter()
    packed = pack_basis_encoder_packets(tuple(source_packets)).encoder
    torch.cuda.synchronize(session.device)
    elapsed = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(session.device) - baseline
    relations = []
    row_base = complete_base = population_base = 0
    for packet in source_packets:
        layout = packet.content_layout
        limit = row_base + packet.rows.values.shape[0]
        for name, offset in (
            ('complete_row_storage_positions', complete_base),
            ('projection_family_ids', 0),
            ('population_sigma_positions', population_base),
        ):
            observed = getattr(packed.content_layout, name)[row_base:limit]
            expected = getattr(layout, name) + offset
            relations.append({'column': name, 'row_begin': row_base,
                'row_count': limit - row_base,
                'unequal_scalars': int((observed != expected).sum())})
        row_base = limit
        complete_base += packet.complete_row_count
        population_base += layout.population_sigma.statistical_class_ids.numel()
    epsilon_relations = []
    coefficient_base = candidate_base = document_base = edge_base = 0
    for packet in source_packets:
        source_relation = packet.epsilon_ztc
        source_sequence = source_relation.sequence
        source_candidates = source_sequence.candidates
        n = source_candidates.edge_positions.shape[0]
        count = source_sequence.sequence_positions.shape[0]
        for name, offset in (
            ('edge_positions', edge_base), ('query_sequence_positions', 0),
            ('parent_key_positions', coefficient_base), ('document_ids', document_base),
        ):
            expected = getattr(source_candidates, name) + offset
            observed = getattr(packed.epsilon_ztc.sequence.candidates, name)[candidate_base:candidate_base+n]
            epsilon_relations.append({'column': name, 'candidate_begin': candidate_base,
                'unequal_scalars': int((expected != observed).sum())})
        for name in ('log_critical_epsilon', 'objective_denominators'):
            expected = getattr(source_relation.targets, name)
            observed = getattr(packed.epsilon_ztc.targets, name)[candidate_base:candidate_base+n]
            epsilon_relations.append({'column': name, 'candidate_begin': candidate_base,
                'unequal_scalars': int((expected != observed).sum())})
        expected = source_sequence.sequence_positions
        observed = packed.epsilon_ztc.sequence.sequence_positions[coefficient_base:coefficient_base+count]
        epsilon_relations.append({'column': 'coefficient_sequence_positions',
            'candidate_begin': candidate_base, 'unequal_scalars': int((expected != observed).sum())})
        coefficient_base += count
        candidate_base += n
        document_base += source_sequence.document_offsets.shape[0] - 1
        edge_base += packet.edge_count
    write_json_atomic(args.output/'heterogeneous-packing.json', {
        'source_packet_count': len(source_packets),
        'constructed_row_count': row_base,
        'complete_row_count': complete_base,
        'packing_seconds': elapsed,
        'additional_peak_allocated_bytes': peak,
        'relations': relations,
        'epsilon_relations': epsilon_relations,
    }, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--profile-preparation', action='store_true',
                        help='Observe source preparation operations in this diagnostic only.')
    parser.add_argument('--sample-count', type=int, default=8192)
    interventions = ['identical_repeat', 'coefficient_negation', 'coefficient_double',
                     'coefficient_sign_scramble', 'coefficient_zero', 'latent_zero',
                     'latent_row_permutation', 'metadata_zero',
                     'encoder_output_norm_bypass', 'decoder_output_norm_bypass',
                     'both_output_norm_bypass']
    parser.add_argument('--interventions', nargs='*', choices=interventions, default=interventions,
                        help='Named counterfactuals after the reference; empty selects reference and correspondence only')
    measure(parser.parse_args())


if __name__ == '__main__':
    main()
