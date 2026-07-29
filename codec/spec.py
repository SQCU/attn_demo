import json
import math
import types


def _ns(d):
    return types.SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v
                                    for k, v in d.items()})


def _validate_performance_policy(experiment, kind):
    required = (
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
        "learning_rate",
        "compile_mode",
        "tf32",
        "train_log_every_updates",
        "log_flush_seconds",
    )
    missing = [name for name in required if name not in experiment]
    if missing:
        raise ValueError(
            f"{kind} experiment is missing explicit performance "
            f"policy fields: {', '.join(missing)}"
        )

    microbatch = int(experiment["microbatch_size"])
    minimum_batch = int(experiment["effective_batch_min"])
    initial_batch = int(experiment["effective_batch_initial"])
    maximum_batch = int(experiment["effective_batch_max"])
    if microbatch <= 0 or minimum_batch < 2 * microbatch:
        raise ValueError(
            f"{kind} effective_batch_min must contain at least two "
            "positive measured microbatches"
        )
    if not minimum_batch <= initial_batch <= maximum_batch:
        raise ValueError(
            f"{kind} effective batch bounds must contain the initial batch"
        )
    if experiment["critical_batch_device_update_interval"] <= 0:
        raise ValueError(
            "critical-batch device update interval must be positive"
        )
    reliability = experiment["critical_batch_min_signal_reliability"]
    if not 0.0 <= reliability <= 1.0:
        raise ValueError(
            "critical-batch signal reliability must lie in [0, 1]"
        )
    if experiment["gradient_clip_norm"] <= 0.0:
        raise ValueError("gradient_clip_norm must be positive")
    if (
        not math.isfinite(experiment["learning_rate"])
        or experiment["learning_rate"] <= 0.0
    ):
        raise ValueError(f"{kind} learning_rate must be finite and positive")
    if experiment["compile_mode"] not in (
        "none",
        "default",
        "reduce-overhead",
        "max-autotune",
    ):
        raise ValueError(f"unknown {kind} compile_mode")
    if not isinstance(experiment["tf32"], bool):
        raise ValueError(f"{kind} tf32 policy must be boolean")
    if (
        experiment["train_log_every_updates"] <= 0
        or experiment["log_flush_seconds"] <= 0.0
    ):
        raise ValueError(f"{kind} logging cadence values must be positive")


def _validate_codex_iv(cfg):
    codebook = cfg["codebook"]
    if codebook["entries"] < 2:
        raise ValueError("codex_iv needs at least two active atom entries")
    if codebook["entries"] % codebook["dim"]:
        raise ValueError(
            "codex_iv entries must factor into dimensions and amplitudes"
        )
    if codebook["max_components"] < 1:
        raise ValueError("codex_iv max_components must be positive")
    if codebook.get("maximum_amplitude", 4.0) <= 0.0:
        raise ValueError("codex_iv maximum_amplitude must be positive")
    vocabulary_size = (
        int(codebook["entries"]) + 1
    ) ** int(codebook["max_components"])
    if vocabulary_size > 2**63 - 1:
        raise ValueError("codex_iv factorized vocabulary exceeds int64 token IDs")

    field_width = int(cfg["width"]["brick"])
    vector_width = int(codebook["dim"])
    if field_width % 2:
        raise ValueError("codex_iv reversible field width must be even")
    if field_width % vector_width:
        raise ValueError("codex_iv codebook.dim must divide width.brick")
    if vector_width % 2:
        raise ValueError("codex_iv radial vector dimension must be even")

    reversible = cfg["reversible"]
    kernel = reversible.get("kernel")
    if kernel not in (
        "identity_v0",
        "routed_sparse_v1",
        "streamed_householder_v2",
    ):
        raise ValueError(
            "codex_iv reversible.kernel must be identity_v0, "
            "routed_sparse_v1, or streamed_householder_v2"
        )
    expected_blocks = (
        0
        if kernel in ("identity_v0", "streamed_householder_v2")
        else None
    )
    if expected_blocks is not None and reversible["blocks"] != expected_blocks:
        raise ValueError(
            f"codex_iv {kernel} requires reversible.blocks == 0"
        )
    if kernel == "routed_sparse_v1" and reversible["blocks"] < 1:
        raise ValueError(
            "codex_iv routed_sparse_v1 requires positive reversible.blocks"
        )
    if kernel == "streamed_householder_v2":
        householder = reversible.get("householder")
        if not isinstance(householder, dict):
            raise ValueError(
                "streamed_householder_v2 requires reversible.householder"
            )
        for name in (
            "reflectors",
            "value_rows",
            "coordinates",
            "reflector_panel",
        ):
            value = householder.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"codex_iv reversible.householder.{name} must be "
                    "a positive integer"
                )
        if householder["reflectors"] % 2:
            raise ValueError(
                "identity-initialized Householder reflector count must be even"
            )
        seed = householder.get("initialization_seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(
                "codex_iv Householder initialization seed must be "
                "a nonnegative integer"
            )
        if householder.get("accumulation_dtype") not in (
            "float32",
            "float64",
        ):
            raise ValueError(
                "codex_iv Householder accumulation dtype must be "
                "float32 or float64"
            )
    if reversible["projection_bias"] is not False:
        raise ValueError(
            "codex_iv reversible projections must be bias-free so zero "
            "coefficients remain a fixed point"
        )
    if (
        reversible["input_initialization_std"] <= 0.0
        or reversible["output_initialization_std"] <= 0.0
    ):
        raise ValueError(
            "codex_iv projection initialization scales must be positive; "
            "the reversible gate controls identity"
        )
    gate_initialization = reversible["gate_initialization"]
    maximum_update_fraction = reversible["maximum_update_fraction"]
    if (
        not math.isfinite(gate_initialization)
        or not math.isfinite(maximum_update_fraction)
        or not 0.0 < maximum_update_fraction < 1.0
        or abs(gate_initialization) >= maximum_update_fraction
    ):
        raise ValueError(
            "codex_iv reversible gate initialization must have finite "
            "magnitude below maximum_update_fraction in (0, 1)"
        )

    attention = cfg["sparse_attention"]
    for name in ("block_size", "routes", "selected_routes", "source_capacity"):
        if attention[name] < 1:
            raise ValueError(f"codex_iv sparse_attention.{name} must be positive")
    if attention["selected_routes"] > attention["routes"]:
        raise ValueError(
            "codex_iv selected sparse-attention routes exceed route count"
        )
    if attention.get("causal") is not True:
        raise ValueError("codex_iv sparse attention must be explicitly causal")
    if (
        attention["router_temperature"] <= 0.0
        or attention["support_temperature"] <= 0.0
    ):
        raise ValueError("codex_iv sparse-attention temperatures must be positive")
    if not isinstance(attention["router_bias"], bool):
        raise ValueError("codex_iv sparse_attention.router_bias must be boolean")

    feed_forward = cfg["sparse_ffn"]
    for name in ("experts", "rank", "top_k"):
        if feed_forward[name] < 1:
            raise ValueError(f"codex_iv sparse_ffn.{name} must be positive")
    if feed_forward["top_k"] > feed_forward["experts"]:
        raise ValueError("codex_iv sparse FFN top_k exceeds expert count")
    capacity = feed_forward.get("capacity")
    if capacity is not None and capacity < 1:
        raise ValueError("codex_iv sparse_ffn.capacity must be null or positive")
    if feed_forward["capacity_factor"] <= 0.0:
        raise ValueError("codex_iv sparse_ffn.capacity_factor must be positive")
    if not isinstance(feed_forward["router_bias"], bool):
        raise ValueError("codex_iv sparse_ffn.router_bias must be boolean")

    experiment = cfg["experiment"]
    for name in (
        "intercode_radius_knee",
        "intercode_output_radius",
        "intercode_maximum_decoded_radius",
        "tokenizer_temperature",
        "tokenizer_router_strength",
    ):
        if experiment[name] <= 0.0:
            raise ValueError(f"codex_iv experiment.{name} must be positive")
    companding_scale = experiment["intercode_companding_scale"]
    if not 0.0 < companding_scale < 1.0:
        raise ValueError(
            "codex_iv intercode_companding_scale must lie in (0, 1)"
        )
    for name in (
        "commitment_weight",
        "codebook_weight",
    ):
        if not math.isfinite(experiment[name]) or experiment[name] < 0.0:
            raise ValueError(
                f"codex_iv experiment.{name} must be finite and nonnegative"
            )
    minimum_tokens = int(experiment["train_token_min"])
    maximum_tokens = int(experiment["train_token_max"])
    if not 1 <= minimum_tokens <= maximum_tokens <= int(codebook["tokens"]):
        raise ValueError(
            "codex_iv training token range must lie within codebook.tokens"
        )
    budgets = [int(value) for value in experiment["eval_budgets"]]
    if (
        not budgets
        or budgets != sorted(set(budgets))
        or budgets[0] < 1
        or budgets[-1] > int(codebook["tokens"])
    ):
        raise ValueError(
            "codex_iv eval_budgets must be increasing and within token capacity"
        )
    if not 0.0 < experiment["aspect_ratio_min"] <= experiment["aspect_ratio_max"]:
        raise ValueError("codex_iv aspect-ratio range must be positive and ordered")
    _validate_performance_policy(experiment, "codex_iv")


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
        _validate_performance_policy(
            cfg.get("experiment", {}),
            "codex_iii",
        )
    elif kind == "codex_iv":
        _validate_codex_iv(cfg)
    else:
        raise ValueError(f"unknown codebook kind {kind!r}")
    if cfg["width"]["chunk"] < 1:
        raise ValueError("width.chunk must be >= 1")
    if cfg["mask"]["block"] & (cfg["mask"]["block"] - 1):
        raise ValueError("mask.block must be a power of two")
    return _ns(cfg)
