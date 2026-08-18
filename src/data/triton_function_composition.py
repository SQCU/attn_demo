"""Construction-time composition of configured Triton source functionals."""

import linecache

import triton
import triton.language as tl


def compose_analytic_moment_functionals(
    functionals: tuple[object, ...],
):
    """Compile one moment functional from an ordered configured function set.

    Triton cannot index a tuple of JIT functions from its DSL.  The source
    configuration is nevertheless program structure, unlike document kind or
    image depth.  This compiler resolves that structure once and returns one
    ordinary JIT functional whose only runtime selector is the producer
    ordinal authored by the device scheduler.
    """

    arguments = (
        "producer",
        "artifact_id",
        "parameter",
        "integer_parameter",
        "artifact_float_values",
        "artifact_integer_values",
        "descriptors",
        "top",
        "left",
        "size",
        "height",
        "width",
        "active",
        "max_bits",
    )
    lines = [f"def configured_moments({', '.join(arguments)}):"]
    initializers = (
        ("terminal", "tl.int1"),
        ("support", "tl.int1"),
        ("sum0", "tl.float32"),
        ("sum1", "tl.float32"),
        ("sum2", "tl.float32"),
        ("square0", "tl.float32"),
        ("square1", "tl.float32"),
        ("square2", "tl.float32"),
    )
    for name, dtype in initializers:
        lines.append(f"    {name} = tl.zeros(top.shape, {dtype})")
    leaf_arguments = ", ".join(arguments[1:-2])
    names = tuple(name for name, _dtype in initializers)
    namespace = {"tl": tl, "__name__": __name__}
    for index, functional in enumerate(functionals):
        function_name = f"_configured_function_{index}"
        namespace[function_name] = functional
        lines.extend(
            (
                f"    selected_{index} = active & (producer == {index})",
                f"    values_{index} = {function_name}(",
                f"        {leaf_arguments},",
                f"        selected_{index},",
                "        max_bits,",
                "    )",
            )
        )
        for output, name in enumerate(names):
            lines.append(
                f"    {name} = tl.where(selected_{index}, "
                f"values_{index}[{output}], {name})"
            )
    lines.append(f"    return ({', '.join(names)})")
    source = "\n".join(lines) + "\n"
    identity = "_".join(
        getattr(functional, "__name__", f"f{index}")
        for index, functional in enumerate(functionals)
    )
    filename = f"<attn_demo_configured_moments_{identity}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    exec(compile(source, filename, "exec"), namespace)
    return triton.jit(namespace["configured_moments"])


__all__ = ["compose_analytic_moment_functionals"]
