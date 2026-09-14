"""Profile production ragged preparation and joint forward/backward, without optimizer updates."""
from __future__ import annotations
import argparse
import cProfile
import io
from pathlib import Path
import pstats
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import load_task_basis_checkpoint, task_basis_checkpoint_policy
from codec.sit_task_basis_checkpoint_evaluation import open_task_basis_checkpoint_evaluation_session
from codec.task_basis_experiment import resolve_pdf_runtime, open_task_basis_training_experiment
from codec.task_basis_presentation import task_basis_selection_for_step
from codec.task_basis_source_operations import prepare_task_basis_sources, pack_task_basis_sources, plan_covers
from src.data.header import TaskBasisSource, TaskBasisDocumentLayoutTemplateCache
from src.dnn.modules.task_basis_operations import allocate_task_basis_optimizer_router_load_counts
from tools.train_sit_task_basis import _packed_training_cover_round, _gradient_accumulation_update
from tools.task_basis_training_runtime import draw_task_basis_training_batch, training_batch_geometry
from src.artifact_publication import write_json_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device-trace', action='store_true')
    parser.add_argument('--device-summary', action='store_true',
                        help='Collect the device timing table without publishing a full event trace')
    parser.add_argument('--reference-gradients', type=Path)
    parser.add_argument('--physical-row-capacity', type=int,
                        help='Explicit allocator-capacity intervention; checkpoint and task contract stay bound')
    parser.add_argument('--training-batch', action='store_true',
                        help='Profile the configured full independently sampled optimizer-batch gradient accumulation')
    args = parser.parse_args()
    loaded = load_configuration(args.configuration)
    configuration = loaded.values
    checkpoint = load_task_basis_checkpoint(args.checkpoint, task_basis_checkpoint_policy(configuration))
    if args.training_batch:
        experiment = open_task_basis_training_experiment(loaded)
        model = experiment.model
        geometry = training_batch_geometry(configuration['training'], configuration['execution'])
        if args.physical_row_capacity is not None:
            geometry = geometry._replace(physical_row_capacity=args.physical_row_capacity)
        layout_cache = TaskBasisDocumentLayoutTemplateCache(
            configuration['execution']['task_basis_document_continuation']['layout_template_capacity'])
    else:
        session = open_task_basis_checkpoint_evaluation_session(checkpoint, configuration, device_name='cuda:0')
        if args.physical_row_capacity is not None:
            session = session._replace(physical_row_capacity=args.physical_row_capacity)
        model = session.model
    model.load_state_dict(checkpoint.model_state, strict=True)
    model.train()
    args.output.mkdir(parents=True, exist_ok=True)
    measurements = []
    backbone_rows = []
    def record_backbone(name):
        def record(module, operands):
            backbone_rows.append({'backbone': name, 'rows': operands[0].shape[0],
                                  'gradient_enabled': torch.is_grad_enabled()})
        return record
    handles = [backbone.register_forward_pre_hook(record_backbone(name))
               for name, backbone in [('encoder', model.encoder.backbone),
                                      ('decoder', model.decoder.backbone)]]
    weights = configuration['model']['task_basis_loss']
    for repeat in range(2):
        torch.manual_seed(0)
        backbone_rows.clear()
        profile = cProfile.Profile()
        device_profile = (torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) if (args.device_trace or args.device_summary) and repeat == 1 else None)
        torch.cuda.synchronize()
        if device_profile is not None:
            device_profile.start()
        profile.enable()
        if args.training_batch:
            started = time.perf_counter()
            training = configuration['training']
            selection, replay_seed = task_basis_selection_for_step(training, 0)
            batch = draw_task_basis_training_batch(configuration['population']['training'],
                tuple(member.name for member in experiment.source_members),
                {member.name: 0 for member in experiment.source_members}, 0, geometry)
            acquisition_bytes = configuration['execution']['task_basis_document_continuation']['value_acquisition_byte_capacity']
            plans = plan_covers(experiment.source_members, experiment.sources, configuration['model'],
                experiment.device, batch.physical_microbatches, layout_cache, acquisition_bytes)
            torch.cuda.synchronize()
            prepared_at = time.perf_counter()
            model.zero_grad(set_to_none=True)
            update = _gradient_accumulation_update(model, experiment.device, plans, geometry.batch_size,
                selection, replay_seed, resolve_pdf_runtime((experiment.pdf_runtime,), selection.pdf),
                acquisition_bytes, geometry.physical_row_capacity,
                weights['coefficient_value'], weights['realized_support'], weights['intrinsic_sparsity_field'],
                weights['epsilon_ztc_estimator'], weights['metadata_rvq'],
                configuration['model']['coefficient_support_energy'])
            torch.cuda.synchronize()
            finished = time.perf_counter()
            measurements.append({'repeat': repeat, 'documents': geometry.batch_size,
                'physical_microbatch_documents': geometry.microbatch_size,
                'source_plan_seconds': prepared_at-started,
                'cover_preparation_forward_backward_seconds': finished-prepared_at,
                'backbone_calls': update.physical_backbone_call_count, 'objective': float(update.objective),
                'backbone_rows': list(backbone_rows), 'physical_row_capacity': geometry.physical_row_capacity,
                'scope': 'fixed independently drawn training batch; model-dtype gradients; no optimizer update'})
        else:
            for population, layout in zip(session.populations, session.layouts, strict=True):
                for coordinate in population.selection_coordinates:
                    started = time.perf_counter()
                    with torch.no_grad():
                        prepared = pack_task_basis_sources(prepare_task_basis_sources(
                            (TaskBasisSource(population.member, population.source, population.plan),),
                            (layout,), *coordinate,
                            resolve_pdf_runtime(session.pdf_runtimes, coordinate.selection.pdf),
                            session.device, maximum_rows_per_cover=session.physical_row_capacity,
                            value_acquisition_byte_capacity=session.value_acquisition_byte_capacity,
                            retain_terminal_source_form=False,
                        ))
                    torch.cuda.synchronize()
                    prepared_at = time.perf_counter()
                    count = prepared.packed.encoder.rows.layout.document_offsets.shape[0] - 1
                    model.zero_grad(set_to_none=True)
                    loss, calls = _packed_training_cover_round(
                        model, prepared, count, session.physical_row_capacity,
                        allocate_task_basis_optimizer_router_load_counts(model, session.device),
                        weights['coefficient_value'], weights['realized_support'],
                        weights['intrinsic_sparsity_field'], weights['epsilon_ztc_estimator'],
                        weights['metadata_rvq'], configuration['model']['coefficient_support_energy'],
                    )
                    torch.cuda.synchronize()
                    finished = time.perf_counter()
                    measurements.append({'repeat': repeat, 'documents': count,
                        'preparation_seconds': prepared_at-started,
                        'joint_forward_backward_seconds': finished-prepared_at,
                        'backbone_calls': calls, 'objective': float(loss),
                        'backbone_rows': list(backbone_rows),
                        'physical_row_capacity': session.physical_row_capacity,
                        'selected_coefficient_rows': prepared.packed.encoder.rows.values.shape[0]})
        profile.disable()
        if device_profile is not None:
            device_profile.stop()
            if args.device_trace:
                device_profile.export_chrome_trace(str(args.output/'device-trace.json'))
            (args.output/'device-profile.txt').write_text(
                device_profile.key_averages(group_by_input_shape=True).table(
                    sort_by='self_cuda_time_total', row_limit=80))
        if repeat == 1:
            torch.save({name: parameter.grad.detach().cpu()
                        for name, parameter in model.named_parameters()
                        if parameter.grad is not None}, args.output/'gradients.pt')
        profile.dump_stats(args.output/f'pass-{repeat}.prof')
        output = io.StringIO()
        pstats.Stats(profile, stream=output).sort_stats('cumulative').print_stats(100)
        pstats.Stats(profile, stream=output).sort_stats('tottime').print_stats(70)
        (args.output/f'pass-{repeat}.txt').write_text(output.getvalue())
        write_json_atomic(args.output/'profile.json', {'configuration': str(args.configuration),
            'checkpoint': str(args.checkpoint), 'measurements': measurements}, indent=2)
        print(measurements[-1], flush=True)
    if args.reference_gradients is not None:
        reference = torch.load(args.reference_gradients, map_location='cpu', weights_only=True)
        measured = torch.load(args.output/'gradients.pt', map_location='cpu', weights_only=True)
        rows = []
        for name in sorted(reference.keys() & measured.keys()):
            left, right = reference[name].double(), measured[name].double()
            ref_energy, measured_energy = left.square().sum(), right.square().sum()
            difference_energy = (right-left).square().sum()
            rows.append({'parameter': name, 'scalar_count': left.numel(),
                'reference_energy': float(ref_energy),
                'measured_energy': float(measured_energy),
                'difference_energy': float(difference_energy),
                'inner_product': float((left*right).sum()),
                'maximum_absolute_difference': float((right-left).abs().max())})
        write_json_atomic(args.output/'gradient-comparison.json', {
            'reference': str(args.reference_gradients),
            'missing_parameters': sorted(reference.keys()-measured.keys()),
            'additional_parameters': sorted(measured.keys()-reference.keys()),
            'parameters': rows,
        }, indent=2)
    model.zero_grad(set_to_none=True)
    for handle in handles:
        handle.remove()

if __name__ == '__main__':
    main()
