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
        experiment = cfg.get("experiment", {})
        required_performance_policy = (
            "microbatch_size",
            "microbatch_probe",
            "effective_batch_min",
            "effective_batch_initial",
            "effective_batch_max",
            "gradient_noise_sketch_seed",
            "critical_batch_device_update_interval",
            "critical_batch_min_effective_observations",
            "critical_batch_min_signal_reliability",
            "critical_batch_max_target_change_factor",
            "gradient_clip_norm",
            "compile_mode",
            "tf32",
            "train_log_every_updates",
            "log_flush_seconds",
        )
        missing = [
            name
            for name in required_performance_policy
            if name not in experiment
        ]
        if missing:
            raise ValueError(
                "codex_iii experiment is missing explicit performance "
                f"policy fields: {', '.join(missing)}"
            )
        microbatch = int(experiment["microbatch_size"])
        minimum_batch = int(experiment["effective_batch_min"])
        initial_batch = int(experiment["effective_batch_initial"])
        maximum_batch = int(experiment["effective_batch_max"])
        if microbatch <= 0 or minimum_batch < 2 * microbatch:
            raise ValueError(
                "codex_iii effective_batch_min must contain at least two "
                "positive measured microbatches"
            )
        if not minimum_batch <= initial_batch <= maximum_batch:
            raise ValueError(
                "codex_iii effective batch bounds must contain the initial batch"
            )
        if experiment["critical_batch_device_update_interval"] <= 0:
            raise ValueError(
                "critical-batch device update interval must be positive"
            )
        reliability = experiment[
            "critical_batch_min_signal_reliability"
        ]
        if not 0.0 <= reliability <= 1.0:
            raise ValueError(
                "critical-batch signal reliability must lie in [0, 1]"
            )
        if experiment["gradient_clip_norm"] <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        if experiment["compile_mode"] not in (
            "none",
            "default",
            "reduce-overhead",
            "max-autotune",
        ):
            raise ValueError("unknown codex_iii compile_mode")
        if not isinstance(experiment["tf32"], bool):
            raise ValueError("codex_iii tf32 policy must be boolean")
        if (
            experiment["train_log_every_updates"] <= 0
            or experiment["log_flush_seconds"] <= 0.0
        ):
            raise ValueError(
                "codex_iii logging cadence values must be positive"
            )
    else:
        raise ValueError(f"unknown codebook kind {kind!r}")
    if cfg["width"]["chunk"] < 1:
        raise ValueError("width.chunk must be >= 1")
    if cfg["mask"]["block"] & (cfg["mask"]["block"] - 1):
        raise ValueError("mask.block must be a power of two")
    return _ns(cfg)
