"""Device parity for emitted section kernels — emitted must mean RUNS.

For each distinct kernel sig in an emission ledger: rebuild the model's
exported graph, capture REAL intermediate values at the first site that
emitted the sig (one FX interpretation of the whole graph), replay the
chunk's real ops as the reference, run the self-describing kernel
through emitted_section_runtime.bind, and record max_abs / max_rel per
output. Errors are values; the report row for a failed sig carries the
named reason instead of numbers. Nothing is gated here — the numbers
are the record (the erf->tanh rewrite's documented ~6e-3 rel is
expected to appear as itself, not be filtered).

Usage: run_section_parity.py emission_ledger.json out_report.json
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from direct_style import attempt, error_string, write_json_atomic
from emit_sheaf_sections import fx_index, split_at_contractions
from emitted_section_runtime import bind
from lowering_segments import segment_callable


def first_sites(ledger: dict) -> list:
    seen = set()
    rows = []
    for record in ledger["ledger"]:
        for chunk in record.get("chunks", []):
            sig = chunk.get("sig")
            if sig and sig not in seen:
                seen.add(sig)
                rows.append({"sig": sig, "section": record, "chunk": chunk})
    return rows


def capture_env(gm, exported, example, needed: set) -> tuple:
    """One interpretation of the exported graph, keeping only ``needed``."""

    state = dict(exported.state_dict)
    constants = getattr(exported, "constants", {}) or {}
    args = []
    for spec in exported.graph_signature.input_specs:
        kind = str(spec.kind).split(".")[-1].lower()
        if kind == "user_input":
            args.append(example)
        elif spec.target in state:
            args.append(state[spec.target])
        elif spec.target in constants:
            args.append(constants[spec.target])
        else:
            return None, f"unresolvable_input: {spec.target} ({kind})"

    captured = {}

    class Keep(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node.name in needed:
                captured[node.name] = value
            return value

    _, run_error = attempt(lambda: Keep(gm).run(*args))
    if run_error is not None:
        return None, f"graph_interpretation: {run_error}"
    return captured, None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("emission_ledger")
    parser.add_argument("out_report")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    import timm

    ledger = json.loads(Path(arguments.emission_ledger).read_text())
    model_name = ledger["model"]
    torch.manual_seed(arguments.seed)
    model = timm.create_model(model_name, pretrained=False).eval()
    example = torch.randn(ledger.get("example_batch", 2), *model.default_cfg["input_size"])
    exported, export_error = attempt(lambda: torch.export.export(model, (example,)))
    report = {"model": model_name, "device": None, "seed": arguments.seed, "rows": []}
    if export_error is not None:
        report["error"] = f"export: {export_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    gm = exported.graph_module
    index = fx_index(gm)
    report["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    sites = first_sites(ledger)
    needed = {e["name"] for site in sites for e in site["chunk"].get("externals", [])}
    env, env_error = capture_env(gm, exported, example, needed)
    if env_error is not None:
        report["error"] = env_error
        write_json_atomic(arguments.out_report, report)
        print(env_error)
        return

    for site in sites:
        sig, chunk = site["sig"], site["chunk"]
        row = {"sig": sig, "anchor_node": chunk.get("anchor_node"),
               "kernel": chunk.get("kernel")}
        report["rows"].append(row)
        # Rebuild the chunk's node list from the recorded fx_span — the
        # ledger names the interval's first and last FX nodes directly.
        span = site["section"].get("fx_span")
        if not span:
            row["reason"] = "span_rebuild: section without fx_span"
            continue
        names = [n.name for n, _m, _k in index]
        if span[0] not in names or span[1] not in names:
            row["reason"] = f"span_rebuild: {span[0]}..{span[1]} not in this export"
            continue
        nodes = [n for n, _m, _k in index[names.index(span[0]):names.index(span[1]) + 1]]
        chunk_nodes = next((c for c in split_at_contractions(nodes)
                            if any(n.name == chunk.get("anchor_node") for n in c)), None)
        if chunk_nodes is None:
            row["reason"] = "chunk_rebuild: anchor node not found in span split"
            continue
        replay, external, seg_error = segment_callable(chunk_nodes, gm.graph)
        if seg_error is not None:
            row["reason"] = f"segment: {seg_error}"
            continue
        values = []
        missing = None
        for ext in external:
            if ext.name not in env:
                missing = ext.name
                break
            values.append(env[ext.name])
        if missing is not None:
            row["reason"] = f"uncaptured_external: {missing}"
            continue
        reference, ref_error = attempt(lambda: replay(*values))
        if ref_error is not None:
            row["reason"] = f"reference_replay: {ref_error}"
            continue
        if not isinstance(reference, (tuple, list)):
            reference = (reference,)
        kernel_path = Path(chunk["kernel"])
        if not kernel_path.is_absolute() and not kernel_path.exists():
            # Ledger kernel paths are repo-root-relative; resolve against
            # the ledger file's ancestors (manifest resolution rule).
            for ancestor in Path(arguments.emission_ledger).resolve().parents:
                if (ancestor / kernel_path).exists():
                    kernel_path = ancestor / kernel_path
                    break
        section_call, bind_error = bind(kernel_path, arguments.device)
        if bind_error is not None:
            row["reason"] = f"bind: {bind_error}"
            continue
        outputs, call_error = section_call(*values)
        if call_error is not None:
            row["reason"] = f"call: {call_error}"
            continue
        row["reference_outputs"] = len(reference)
        row["kernel_outputs"] = len(outputs)
        comparisons = []
        for ref, out in zip(reference, outputs):
            ref_device = ref.to(out.device, torch.float32)
            got = out.to(torch.float32)
            if ref_device.shape != got.shape:
                comparisons.append({"shape_mismatch": [list(ref_device.shape), list(got.shape)]})
                continue
            difference = (got - ref_device).abs()
            scale = ref_device.abs().clamp_min(1e-6)
            comparisons.append({"max_abs": float(difference.max()),
                                "max_rel": float((difference / scale).max()),
                                "shape": list(got.shape)})
        row["outputs"] = comparisons

    write_json_atomic(arguments.out_report, report)
    ran = [r for r in report["rows"] if "outputs" in r]
    print(f"{model_name}: {len(ran)}/{len(report['rows'])} sigs ran on {report['device']}")
    for r in report["rows"]:
        if "outputs" in r:
            worst = max((o.get("max_rel", float("inf")) for o in r["outputs"]), default=None)
            print(f"  {r['sig']} @ {r['anchor_node']}: max_rel {worst:.3e} "
                  f"({r['kernel_outputs']}/{r['reference_outputs']} outputs)")
        else:
            print(f"  {r['sig']} @ {r['anchor_node']}: {r['reason'][:110]}")


if __name__ == "__main__":
    main()
