"""Measure production objective gradients on the fixed evaluation population."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import load_task_basis_checkpoint, task_basis_checkpoint_policy
from codec.sit_task_basis_checkpoint_evaluation import open_task_basis_checkpoint_evaluation_session
from codec.task_basis_experiment import resolve_pdf_runtime
from codec.task_basis_source_operations import prepare_task_basis_sources, pack_task_basis_sources
from src.data.header import TaskBasisSource
from src.dnn.modules.task_basis_operations import allocate_task_basis_optimizer_router_load_counts
from tools.train_sit_task_basis import _packed_training_cover_round
from src.artifact_publication import write_json_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    configuration = load_configuration(args.configuration).values
    checkpoint = load_task_basis_checkpoint(args.checkpoint.resolve(), task_basis_checkpoint_policy(configuration))
    session = open_task_basis_checkpoint_evaluation_session(checkpoint, configuration, device_name='cuda:0')
    model = session.model
    model.load_state_dict(checkpoint.model_state, strict=True)
    observations = []
    for population, layout in zip(session.populations, session.layouts, strict=True):
        for coordinate in population.selection_coordinates:
            with torch.no_grad():
                prepared = pack_task_basis_sources(prepare_task_basis_sources(
                    (TaskBasisSource(population.member, population.source, population.plan),),
                    (layout,), *coordinate,
                    resolve_pdf_runtime(session.pdf_runtimes, coordinate.selection.pdf),
                    session.device, maximum_rows_per_cover=session.physical_row_capacity,
                    value_acquisition_byte_capacity=session.value_acquisition_byte_capacity,
                    retain_terminal_source_form=False,
                ))
            packet = prepared.packed.encoder
            targets = packet.intrinsic_sparsity.values.double().flatten()
            count = packet.rows.layout.document_offsets.shape[0] - 1
            record = {
                'source': population.member.name, 'documents': count,
                'intrinsic_target_quantiles': torch.quantile(targets, targets.new_tensor([0., .01, .5, .99, 1.])).tolist(),
                'intrinsic_target_mean_square': targets.square().mean().item(),
                'intrinsic_target_fraction_below_minus_80': targets.lt(-80).double().mean().item(),
                'arms': {},
            }
            observations.append(record)
            coefficient_gradients = {}
            weights = configuration['model']['task_basis_loss']
            for arm in ('coefficient', 'epsilon', 'metadata'):
                model.zero_grad(set_to_none=True)
                loss, calls = _packed_training_cover_round(
                    model, prepared, count, session.physical_row_capacity,
                    allocate_task_basis_optimizer_router_load_counts(model, session.device),
                    weights['coefficient_value'] if arm == 'coefficient' else 0.,
                    weights['realized_support'] if arm == 'metadata' else 0.,
                    weights['intrinsic_sparsity_field'] if arm == 'metadata' else 0.,
                    weights['epsilon_ztc_estimator'] if arm == 'epsilon' else 0.,
                    weights['metadata_rvq'] if arm == 'metadata' else 0.,
                    configuration['model']['coefficient_support_energy'],
                )
                norms = {}
                dots = {}
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    group = '.'.join(name.split('.')[:2])
                    gradient = parameter.grad.detach().float()
                    norms[group] = norms.get(group, 0.) + gradient.double().square().sum().item()
                    if arm == 'coefficient' and name.startswith('encoder.'):
                        coefficient_gradients[name] = gradient.cpu()
                    elif name in coefficient_gradients:
                        dots[group] = dots.get(group, 0.) + (gradient.double() * coefficient_gradients[name].to(gradient.device).double()).sum().item()
                record['arms'][arm] = {
                    'loss_per_document': loss.item(), 'backbone_calls': calls,
                    'gradient_l2_by_module': {k: v ** .5 for k, v in norms.items()},
                    'gradient_dot_coefficient_by_module': dots,
                }
                print(population.member.name, arm, loss.item(), flush=True)
                write_json_atomic(args.output, {'checkpoint': str(args.checkpoint), 'observations': observations}, indent=2)
    model.zero_grad(set_to_none=True)


if __name__ == '__main__':
    main()
