"""Report static encoder/decoder compute allowed by A/B ZTP row retention."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402


def _ffn_flops_per_row(backbone: dict[str, object]) -> int:
    hidden = int(backbone["hidden_dim"])
    ffn = backbone["detail_ffn"]
    if ffn is None:
        return 4 * hidden * int(backbone["detail_intermediate_dim"])
    routed = (
        int(ffn["top_k"])
        * int(ffn["expert_intermediate_dim"])
    )
    shared = (
        int(ffn["num_shared_experts"])
        * int(ffn["expert_intermediate_dim"])
    )
    residual = (
        int(ffn["intermediate_dim"])
        if bool(ffn["residual_dense_gelu"])
        else 0
    )
    return 6 * hidden * (routed + shared) + 4 * hidden * residual


def _causal_pairs(rows: float, window: int) -> float:
    live = max(0.0, rows)
    width = min(live, float(window))
    return live * width - 0.5 * width * max(0.0, width - 1.0)


def _trunk_flops(
    backbone: dict[str, object],
    rows: float,
) -> dict[str, float]:
    hidden = int(backbone["hidden_dim"])
    layers = int(backbone["num_layers"])
    projection = layers * 8.0 * rows * hidden * hidden
    ffn = layers * rows * _ffn_flops_per_row(backbone)
    attention = (
        layers
        * 4.0
        * hidden
        * _causal_pairs(rows, int(backbone["context_length"]))
    )
    return {
        "projection": projection,
        "ffn": ffn,
        "attention": attention,
        "total": projection + ffn + attention,
    }


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--encoder-retentions",
        type=float,
        nargs="+",
        default=(1.0, 0.75, 0.5, 0.25),
    )
    parser.add_argument(
        "--public-retentions",
        type=float,
        nargs="+",
        default=(1.0, 0.75, 0.5, 0.25),
    )
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.config)
    model = configuration["model"]
    configured_tokens = model["tokens_per_scale"]
    content_rows = (
        int(configured_tokens) * int(model["scale_count"])
        if isinstance(configured_tokens, int)
        else sum(int(value) for value in configured_tokens)
    )
    encoder_backbone = model["encoder_backbone"]
    decoder_backbone = model["decoder_backbone"]
    baseline_encoder = _trunk_flops(encoder_backbone, content_rows)
    baseline_decoder = _trunk_flops(decoder_backbone, content_rows)
    baseline_total = baseline_encoder["total"] + baseline_decoder["total"]
    def estimate(
        mode: str,
        encoder_retention: float,
        public_retention: float | None,
    ) -> dict[str, object]:
        encoder_rows = content_rows * encoder_retention
        public_live_rows = (
            encoder_rows
            if public_retention is None
            else encoder_rows * public_retention
        )
        absolute_live_fraction = public_live_rows / content_rows
        expected_skip_runs = (
            0.0
            if public_retention is None
            else (
                content_rows
                * absolute_live_fraction
                * (1.0 - absolute_live_fraction)
            )
        )
        decoder_rows = (
            content_rows
            if public_retention is None
            else public_live_rows + expected_skip_runs
        )
        encoder = _trunk_flops(encoder_backbone, encoder_rows)
        decoder = _trunk_flops(decoder_backbone, decoder_rows)
        total = encoder["total"] + decoder["total"]
        return {
            "mode": mode,
            "encoder_retention": encoder_retention,
            "public_retention_given_encoder": public_retention,
            "encoder_rows": encoder_rows,
            "public_live_rows": public_live_rows,
            "expected_iid_skip_runs": expected_skip_runs,
            "decoder_event_rows": decoder_rows,
            "encoder": encoder,
            "decoder": decoder,
            "codec_trunk_flops": total,
            "codec_trunk_flop_fraction": _ratio(total, baseline_total),
            "codec_trunk_compute_upper_bound_speedup": _ratio(
                baseline_total,
                total,
            ),
        }

    rows = [
        estimate("neither", 1.0, None),
        *(
            estimate("A", retention, None)
            for retention in arguments.encoder_retentions
        ),
        *(
            estimate("B", 1.0, retention)
            for retention in arguments.public_retentions
        ),
        *(
            estimate("A+B", encoder_retention, public_retention)
            for encoder_retention in arguments.encoder_retentions
            for public_retention in arguments.public_retentions
        ),
    ]
    print(json.dumps({
        "format": "ztp_sparsity_static_compute_v1",
        "configuration": str(arguments.config),
        "maximum_content_rows_per_document": content_rows,
        "public_event_grammar": (
            "one_literal_skip_delta_only_at_each_nonzero_address_jump, "
            "otherwise_one_live_latent"
        ),
        "baseline": {
            "encoder": baseline_encoder,
            "decoder": baseline_decoder,
            "codec_trunk_flops": baseline_total,
        },
        "retention_grid": rows,
        "excluded": [
            "coefficient projections",
            "three shared epsilon successor heads",
            "normalization and routing elementwise operations",
            "backward and optimizer constants",
            "kernel launch and memory traffic",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
