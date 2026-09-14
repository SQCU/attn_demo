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
    args = parser.parse_args()
    configuration = load_configuration(args.configuration).values
    checkpoint = load_task_basis_checkpoint(args.checkpoint.resolve(), task_basis_checkpoint_policy(configuration))
    session = open_task_basis_checkpoint_evaluation_session(checkpoint, configuration, device_name="cuda:0")
    model = session.model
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
        reports[arm] = str(evaluate_checkpoint_in_session(args.checkpoint.resolve(), checkpoint, session, output_suffix="conditioning_" + arm, publish_artifacts=True).relative_to(ROOT))
        for handle in erasures:
            handle.remove()
    for handle in handles:
        handle.remove()
    write_json_atomic(args.output, {"checkpoint": str(args.checkpoint), "reports": reports, "observations": observations.records}, indent=2)


if __name__ == "__main__":
    main()
