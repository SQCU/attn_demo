"""Build the explicit established-RNG Dragon parameter artifact."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import sysconfig

from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "dragon_draw_params.cpp"
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--build-directory", type=Path, required=True)
    arguments = parser.parse_args()
    build_directory = arguments.build_directory.expanduser().resolve()
    build_directory.mkdir(parents=True, exist_ok=True)
    module = load(
        name="attn_demo_dragon_draw_params",
        sources=(str(SOURCE),),
        build_directory=str(build_directory),
        is_python_module=False,
        verbose=True,
    )
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    destination = ARTIFACT_DIRECTORY / f"dragon_draw_params{suffix}"
    ARTIFACT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(module), destination)
    print(destination)


if __name__ == "__main__":
    main()
