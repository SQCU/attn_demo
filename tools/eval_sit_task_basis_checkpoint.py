"""Evaluate the configured task-basis row-PDF selection from one checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint
from codec.sit_configuration_io import load_configuration, merge_configuration
from tools.retention_context import require_retention_invocation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-suffix")
    parser.add_argument("--source-member")
    parser.add_argument("--source-identity", action="append", type=int)
    parser.add_argument("--omit-artifacts", action="store_true")
    arguments = parser.parse_args()
    require_retention_invocation()
    loaded_configuration = load_configuration(arguments.configuration)
    match (arguments.source_member, arguments.source_identity):
        case (None, None):
            pass
        case (str() as source_member, list() as source_identities):
            loaded_configuration = loaded_configuration._replace(
                values=merge_configuration(
                    loaded_configuration.values,
                    {
                        "population": {
                            "evaluation": {
                                "members": {
                                    source_member: {
                                        "source_identities": source_identities,
                                    }
                                },
                            },
                        },
                    },
                ),
            )
        case malformed:
            raise ValueError(
                "--source-member and --source-identity must be supplied together: "
                f"{malformed!r}"
            )
    match arguments.omit_artifacts:
        case True:
            publish_artifacts = False
        case False:
            publish_artifacts = True
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            loaded_configuration.values,
            device_name=arguments.device,
            output_suffix=arguments.output_suffix,
            publish_artifacts=publish_artifacts,
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
