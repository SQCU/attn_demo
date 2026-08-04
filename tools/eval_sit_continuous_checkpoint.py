"""Evaluate one continuous Morton-causal SIT checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--geometry-side", type=int)
    parser.add_argument("--geometry-views", type=int)
    parser.add_argument("--evidence-side", type=int)
    parser.add_argument("--evidence-views", type=int)
    parser.add_argument("--geometry-field", action="append")
    parser.add_argument("--geometry-null", action="append")
    parser.add_argument("--profile")
    parser.add_argument("--last-complete-scales", type=int)
    parser.add_argument("--output-suffix")
    arguments = parser.parse_args()
    evaluation_overrides = {
        name: value
        for name, value in (
            ("geometry_side", arguments.geometry_side),
            ("geometry_views", arguments.geometry_views),
            ("evidence_side", arguments.evidence_side),
            ("evidence_views", arguments.evidence_views),
            ("geometry_field_names", arguments.geometry_field),
            ("geometry_null_names", arguments.geometry_null),
        )
        if value is not None
    }
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            device_name=arguments.device,
            evaluation_profile=arguments.profile,
            evaluation_overrides=evaluation_overrides,
            output_suffix=arguments.output_suffix,
            last_complete_scales=arguments.last_complete_scales,
        )
    )


if __name__ == "__main__":
    main()
