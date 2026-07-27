from pathlib import Path

from codec.spec import load as _load_project_spec


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "codec.json"


def load(path=None):
    """Load the project's codec spec and check the fields this package consumes."""
    spec = _load_project_spec(DEFAULT_CONFIG if path is None else path)
    required = (
        ("codebook", "entries"),
        ("codebook", "dim"),
        ("codebook", "seed"),
        ("codebook", "stages"),
        ("codebook", "tokens"),
        ("width", "model"),
        ("width", "heads"),
        ("width", "head"),
        ("width", "ff"),
        ("width", "brick"),
        ("depth", "encoder"),
        ("depth", "decoder"),
        ("prior", "depth"),
        ("mask", "block"),
        ("mask", "ctx_len"),
        ("dropout", "keep_all"),
        ("rope", "base"),
        ("norm", "eps"),
        ("init", "std"),
        ("k", "ignore"),
    )
    missing = [f"{group}.{name}" for group, name in required
               if not hasattr(getattr(spec, group, object()), name)]
    if missing:
        raise ValueError(f"codec config is missing required fields: {missing}")
    return spec
