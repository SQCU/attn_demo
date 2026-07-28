import json
import types


def _ns(d):
    return types.SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v
                                    for k, v in d.items()})


def load(path):
    with open(path) as fh:
        cfg = json.load(fh)
    if cfg["width"]["heads"] * cfg["width"]["head"] != cfg["width"]["model"]:
        raise ValueError(f"heads {cfg['width']['heads']} * head {cfg['width']['head']} "
                         f"!= model {cfg['width']['model']}")
    codebook = cfg["codebook"]
    kind = codebook.get("kind", "sparse_additive")
    if codebook["dim"] < 1 or codebook["tokens"] < 1:
        raise ValueError("codebook.dim and codebook.tokens must be positive")
    if kind == "sparse_additive":
        if codebook["stages"] < 1 or codebook["entries"] < 1:
            raise ValueError(
                "sparse_additive stages and component entries must be positive"
            )
    elif kind == "lookup_free_binary":
        if codebook["bits"] < 1:
            raise ValueError("lookup_free_binary bits must be positive")
    elif kind == "lookup_free_scalar":
        if codebook["factors"] < 1 or codebook["levels"] < 2:
            raise ValueError(
                "lookup_free_scalar factors must be positive and levels >= 2"
            )
    elif kind == "routed_nvfp4":
        if not 1 <= codebook["active"] <= codebook["dim"]:
            raise ValueError(
                "routed_nvfp4 active count must lie in [1, codebook.dim]"
            )
        if codebook["level_scale"] <= 0:
            raise ValueError("routed_nvfp4 level_scale must be positive")
    elif kind == "codex_iii":
        if codebook["entries"] < 2:
            raise ValueError("codex_iii needs at least two active atom entries")
        if codebook["entries"] % codebook["dim"]:
            raise ValueError(
                "codex_iii entries must factor into dimensions and amplitudes"
            )
        if codebook["max_components"] < 1:
            raise ValueError("codex_iii max_components must be positive")
        if codebook.get("maximum_amplitude", 4.0) <= 0.0:
            raise ValueError("codex_iii maximum_amplitude must be positive")
    else:
        raise ValueError(f"unknown codebook kind {kind!r}")
    if cfg["width"]["chunk"] < 1:
        raise ValueError("width.chunk must be >= 1")
    if cfg["mask"]["block"] & (cfg["mask"]["block"] - 1):
        raise ValueError("mask.block must be a power of two")
    return _ns(cfg)
