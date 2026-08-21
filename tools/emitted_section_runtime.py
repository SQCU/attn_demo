"""Runtime for emitted section kernels: the recorded obligations, honored.

A kernel file's SIGNATURE now carries its full program payload. This
module turns that record into an executable call:

* ``bake_transpose_b`` — the B operand's storage is fed in (K, N)
  orientation (one transpose-contiguous at bind time; the trace already
  consumed the transpose as parity, so the kernel loads straight).
* ``wrapper_collapse`` — >2-D operands are VIEWED to the traced 2-D
  frame with ``.view`` (never reshape: the alias claim is that torch
  proved viewability; a non-viewable runtime tensor must throw, not
  copy).
* row padding — M is padded to the TM multiple with zero rows and the
  tail sliced off after the launch (cutile_kernels' capacity
  discipline). N and K must divide TN/TK exactly; a violation is a
  NAMED refusal, never a wrong launch.
* batched contractions — a payload whose contraction is batched
  launches with grid axis 2 over batch: A / B / element operands are
  3-D (B, M, K) / (B, K, N) / (B, M, N) frames (>3-D A roots
  view-collapse onto the batch axis, same .view discipline), rows view
  to (1, 1, N), and ONLY the M axis pads. Rank and batch-extent
  violations are named refusals.
* ``alias_tail`` — trailing as_strided steps replay on the output's
  STORAGE (as_strided reads storage + offset, so the traced sizes/
  strides apply to our contiguous (M, N) buffer exactly). The recorded
  args are traced-shape-bound: a call at a different leading shape is
  refused by name.
* dtypes — every operand is cast to its TRACED dtype before launch and
  the output buffer takes the traced store dtype. No silent casts.

``bind`` resolves the kernel file + the chunk's dataflow record
(ordered externals <-> payload placeholders) into a closure; the
closure returns ``(outputs, None)`` or ``(None, reason)`` — errors are
values, per the measurement laws.
"""

from __future__ import annotations

from pathlib import Path

import torch

from direct_style import error_string
from tile_synthesis import load_kernel

TM, TN, TK = 128, 128, 64

_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16,
          "float16": torch.float16, "float8_e4m3fn": torch.float8_e4m3fn}


def _signature_of(path: Path):
    import ast

    for line in path.read_text().splitlines():
        if line.startswith("SIGNATURE = "):
            return ast.literal_eval(line[len("SIGNATURE = "):])
    return None


def bind(kernel_path: Path, device: str = "cuda", baked: dict | None = None) -> tuple:
    """Load a self-describing kernel: ``(section_call, None)`` or
    ``(None, reason)``. ``section_call(*externals)`` takes the chunk's
    externals in ledger order (identical to placeholder order).

    ``baked`` maps placeholder names to CONSTANT tensors (weights/biases)
    resolved once at bind time: dtype cast, B orientation, and collapse
    views happen HERE so a captured graph replays no per-call transposes.
    The call then takes only the un-baked placeholders, in order."""

    signature = _signature_of(Path(kernel_path))
    if signature is None or "program" not in signature:
        return None, f"kernel_not_self_describing: {kernel_path}"
    payload = signature["program"]
    kernel, load_error = load_kernel(Path(kernel_path))
    if load_error is not None:
        return None, f"kernel_load: {load_error}"

    steps = payload["steps"]
    a_root, b_root, side_params = payload["roles"]
    bake_transpose_b = payload.get("bake_transpose_b", False)
    collapse = payload.get("wrapper_collapse", {})
    alias_tail = payload.get("alias_tail", [])
    out_dtype = _DTYPE[payload.get("out_dtype", "bfloat16")]
    dtypes = payload["dtypes"]
    batched = bool((payload.get("contraction") or {}).get("batched"))
    # Placeholder order is the trace's placeholder list — recover it from
    # the contraction/roles ordering recorded in the payload.
    placeholders = payload.get("placeholders")
    if placeholders is None:
        return None, "payload_without_placeholders (re-emit with current synthesis)"

    dtype_of = dict(zip(placeholders, dtypes))
    baked_values = {}
    for name, tensor in (baked or {}).items():
        if name not in dtype_of:
            return None, f"baked_unknown_placeholder: {name}"
        value = tensor.to(device=device, dtype=_DTYPE[dtype_of[name]])
        if name == b_root and bake_transpose_b:
            value = (value.transpose(-2, -1) if batched else value.t()).contiguous()
        elif name in collapse:
            contract = value.view(-1, value.shape[-1]), None
            value = contract[0]
        elif value.dim() == 1:
            value = value.view(1, -1)
        baked_values[name] = value
    live_placeholders = [p for p in placeholders if p not in baked_values]

    pad_cache: dict = {}

    def padded_copy(key, tensor, padded_leading):
        """Persistent zero-tailed pad buffer per operand: allocated once at
        first (warmup) call, ONE copy kernel per call thereafter — the
        zeros fill never re-enters a captured graph (tail rows are never
        written by any call, so zero stays zero)."""

        shape = (padded_leading,) + tuple(tensor.shape[1:]) if tensor.dim() != 3 else                 (tensor.shape[0], padded_leading) + tuple(tensor.shape[2:])
        buffer = pad_cache.get(key)
        if buffer is None or tuple(buffer.shape) != shape or buffer.dtype != tensor.dtype:
            buffer = tensor.new_zeros(shape)
            pad_cache[key] = buffer
        if tensor.dim() == 3:
            buffer[:, :tensor.shape[1]].copy_(tensor)
        else:
            buffer[:tensor.shape[0]].copy_(tensor)
        return buffer

    def section_call(*externals) -> tuple:
        if len(externals) != len(live_placeholders):
            return None, (f"arity_mismatch: {len(externals)} externals for "
                          f"{len(live_placeholders)} un-baked placeholders")
        values = dict(baked_values)
        for name, tensor in zip(live_placeholders, externals):
            values[name] = tensor.to(device=device, dtype=_DTYPE[dtype_of[name]])

        a = values[a_root]
        if a_root in collapse:
            try:
                # Batched collapse target is (B, M, K): leading dims view
                # onto the batch axis; 2D stays (M, K).
                a = a.view(-1, a.shape[-2], a.shape[-1]) if batched else a.view(-1, a.shape[-1])
            except Exception as error:
                return None, f"collapse_contract_violated: {error_string(error, 120)}"
        if batched:
            if a.dim() != 3:
                return None, f"a_operand_not_3d_after_collapse: {tuple(a.shape)}"
        elif a.dim() != 2:
            return None, f"a_operand_not_2d_after_collapse: {tuple(a.shape)}"

        b = values[b_root]
        if bake_transpose_b and b_root not in baked_values:
            # Orientation at call time only when bake didn't already do it.
            b = (b.transpose(-2, -1) if batched else b.t()).contiguous()
        if batched:
            if b.dim() != 3:
                return None, f"b_operand_not_3d_batched: {tuple(b.shape)}"
            if b.shape[0] != a.shape[0]:
                return None, f"batch_extent_mismatch: A batch={a.shape[0]} B batch={b.shape[0]}"
        elif b.dim() != 2:
            return None, f"b_operand_not_2d: {tuple(b.shape)}"

        batch = a.shape[0] if batched else 1
        rows, k_dim = a.shape[-2], a.shape[-1]
        n_dim = b.shape[-1]
        if b.shape[-2] != k_dim:
            return None, f"contraction_axis_mismatch: A K={k_dim} B K={b.shape[-2]}"
        if k_dim % TK or n_dim % TN:
            return None, f"tile_divisible_violation: K={k_dim}%{TK} N={n_dim}%{TN}"
        padded = (rows + TM - 1) // TM * TM
        if padded != rows:  # pad ONLY the M axis
            a = padded_copy(("a", a_root), a, padded)

        launch_args = []
        for name in placeholders:
            if name == a_root:
                launch_args.append(a)
            elif name == b_root:
                launch_args.append(b)
            else:
                side = values[name]
                if name in collapse and name not in baked_values:
                    try:
                        side = (side.view(-1, side.shape[-2], side.shape[-1]) if batched
                                else side.view(-1, side.shape[-1]))
                    except Exception as error:
                        return None, f"collapse_contract_violated: {error_string(error, 120)}"
                if batched:
                    if side.dim() == 3 and side.shape[1] == rows:  # element pads with A
                        buffer = side.new_zeros((batch, padded, side.shape[2]))
                        buffer[:, :rows] = side
                        side = buffer
                    elif side.dim() == 1:
                        side = side.view(1, 1, -1)
                    elif side.dim() == 2 and side.shape[0] == 1:  # traced (1, N) row
                        side = side.view(1, 1, -1)
                elif side.dim() == 2 and side.shape[0] == rows and padded != rows:
                    side = padded_copy(("side", name), side, padded)  # element operand pads with A
                elif side.dim() == 1:
                    side = side.view(1, -1)
                launch_args.append(side)

        out_shape = (batch, padded, n_dim) if batched else (padded, n_dim)
        out = torch.empty(out_shape, device=a.device, dtype=out_dtype)
        import cuda.tile as ct_runtime

        grid = (padded // TM, n_dim // TN, batch if batched else 1)
        try:
            ct_runtime.launch(torch.cuda.current_stream(), grid, kernel,
                              tuple(launch_args) + (out, TM, TN, TK))
        except Exception as error:
            return None, f"launch: {error_string(error, 200)}"
        result = out[:, :rows] if batched else out[:rows]

        # Tail replay on STORAGE: valid exactly at the traced leading shape.
        tail_values = {}
        base = result.contiguous()
        for step in alias_tail:
            args = step["args"]
            # The tracer records scalar slots as float; as_strided geometry
            # is integral by definition — coerce at this boundary.
            sizes = [int(v) for v in args[1]]
            strides = [int(v) for v in args[2]]
            offset = int(args[3]) if len(args) > 3 else 0
            expected = 1
            for extent, stride in zip(sizes, strides):
                expected = max(expected, (extent - 1) * stride + 1)
            expected += offset
            if expected > base.numel():
                return None, (f"alias_tail_shape_bound: traced strides address "
                              f"{expected} elements, output has {base.numel()}")
            tail_values[step["name"]] = torch.as_strided(base, sizes, strides, offset)

        # The kernel's outputs ARE the payload's recorded outputs, each at
        # its traced shape. Resolution: a tail value when the name is a
        # tail step; identity chains onto tail steps or the store; else
        # the store buffer itself.
        def resolve_output(name):
            seen = set()
            while name in steps and name not in seen:
                seen.add(name)
                if name in tail_values:
                    return tail_values[name]
                step = steps[name]
                if step.get("prim") != "identity":
                    break
                name = step["from"]
            return tail_values.get(name, base)

        outputs = []
        for name, traced_shape in zip(payload.get("outputs", []), payload.get("output_shapes", [])):
            value = resolve_output(name)
            if traced_shape and list(value.shape) != list(traced_shape):
                numel = 1
                for extent in traced_shape:
                    numel *= extent
                if numel != value.numel():
                    return None, (f"output_shape_bound: {name} traced {traced_shape}, "
                                  f"runtime numel {value.numel()}")
                value = value.reshape(traced_shape)
            outputs.append(value)
        if not outputs:
            outputs = [base]
        return tuple(outputs), None

    return section_call, None
