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
    if cfg["reserved"]["content"] >= cfg["codebook"]["entries"]:
        raise ValueError("reserved entries consume the whole vocabulary")
    if cfg["codebook"]["stages"] < 1:
        raise ValueError("codebook.stages must be >= 1")
    if cfg["width"]["chunk"] < 1:
        raise ValueError("width.chunk must be >= 1")
    if cfg["mask"]["block"] & (cfg["mask"]["block"] - 1):
        raise ValueError("mask.block must be a power of two")
    return _ns(cfg)
