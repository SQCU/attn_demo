# the two generic lints, and their planted violations.
#
# neither of these costs the training loop anything. both protect against a mistake that
# is made in SOURCE, at edit time, so both are checked in source at interpreter time:
#   * lint_attention_dtypes -- the 16-bits-per-activation guarantee. a silent upcast on
#     one arm of a comparison turns an architecture result into a precision result.
#   * lint_mask_traffic     -- the ban on materializing a dense [B,H,Q,KV] attention
#     mask on the training path. at B=128 H=12 Q=640 KV=512 that is 503,316,480 bools
#     = 503.3 MB per layer per step, against 55.3 KB for the block-level description.
#
# a lint that finds nothing because it is broken passes every test, so each has a
# planted-violation case.
#
# NOTHING HERE ASSERTS A FROZEN FILE SET. an earlier version of this file asserted
# `DEFAULT_FILES == {"mtp_head.py", "pgptlformer.py"}` exactly, which made the mask lint
# unextendable without breaking a test -- so it reported green over unscanned code while a
# new module materialized dense masks underneath it. the coverage claim below is a
# PROPERTY (every module that builds an attention mask is scanned), and it grows on its
# own when a module is added.

import os
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lint_attention_dtypes as dtl          # noqa: E402
import lint_mask_traffic as mtl              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = pathlib.Path(ROOT)


# ---------------------------------------------------------------------------------
# dtype widening -- the 16bpw/16bpa discipline
# ---------------------------------------------------------------------------------

def test_no_unjustified_dtype_widening_in_the_attention_path():
    unjustified, _ = dtl.check(root=ROOT)
    assert not unjustified, (
        "new dtype-widening site(s) with no recorded numerical justification:\n  "
        + "\n  ".join(f"{f} in {s}: {d}" for f, s, d in unjustified) +
        "\n\nif it is necessary, add it to lint_allowlist_attention_dtypes_mtp.json with the "
        "NUMERICAL reason and put the same reason in a comment at the site. if it is not, "
        "it is a silent upcast masquerading as an architecture result.")


def test_allowlist_has_no_stale_entries():
    """an entry matching nothing is a licence nobody is using; it must go, or the list
    stops meaning anything."""
    _, stale = dtl.check(root=ROOT)
    assert not stale, f"stale allowlist entries: {stale}"


def test_no_autocast_disabled_regions_survive():
    """an arm that runs QK^T, softmax and PV inside autocast(enabled=False) + .float()
    while its counterpart runs bf16 is not comparable to it, at any wall-clock."""
    disabled = [f for f in dtl.scan(root=ROOT) if f["kind"] == "autocast_disabled"]
    assert not disabled, (
        "autocast(enabled=False) region(s) found -- everything inside runs at full "
        "parameter precision, which breaks dtype parity between arms:\n  " +
        "\n  ".join(f"{f['file']}:{f['line']} {f['scope']}" for f in disabled))


def test_dtype_lint_detects_a_planted_upcast(tmp_path):
    p = tmp_path / "planted.py"
    p.write_text(
        "import torch\n"
        "class M:\n"
        "    def attn(self, q, k, v):\n"
        "        with torch.autocast(device_type='cuda', enabled=False):\n"
        "            s = torch.matmul(q.float(), k.to(torch.float32).transpose(-1, -2))\n"
        "        return s.type(torch.float64)\n")
    found = dtl.widening_sites(files=["planted.py"], root=str(tmp_path))
    assert {f["kind"] for f in found} == {"autocast_disabled", "cast_method", "cast_to"}
    unjustified, _ = dtl.check(files=["planted.py"], root=str(tmp_path), allowlists=())
    # .float(), .to(torch.float32), .type(torch.float64), autocast(enabled=False)
    assert len(unjustified) == 4, unjustified


# ---------------------------------------------------------------------------------
# dense mask materialization
# ---------------------------------------------------------------------------------

MASK_MARKERS = ("attn_mask", "mask_mod", "create_block_mask", "flex_attention",
                "scaled_dot_product_attention")


def mask_building_modules():
    """every shipped module that touches an attention mask, discovered rather than
    listed. the lint modules themselves are excluded: they carry these names as DATA
    (the patterns they search for), not as attention code."""
    out = []
    for p in sorted(REPO.rglob("*.py")):
        rel = p.relative_to(REPO).as_posix()
        if rel.startswith(("tests/", ".venv/")) or "__pycache__" in rel:
            continue
        if pathlib.PurePosixPath(rel).name.startswith("lint_"):
            continue
        if any(m in p.read_text(errors="ignore") for m in MASK_MARKERS):
            out.append(rel)
    return out


def test_every_module_that_builds_an_attention_mask_is_scanned():
    """the coverage claim, as a property. this is the check that the frozen
    DEFAULT_FILES assertion used to prevent: a module can be ADDED to the repo and it is
    covered the moment it mentions a mask, with no test to edit first."""
    modules = mask_building_modules()
    assert set(mtl.DEFAULT_FILES) <= set(modules), (
        "the lint's own default list names a file this scan does not reach: "
        f"{sorted(set(mtl.DEFAULT_FILES) - set(modules))}")
    assert len(modules) >= len(mtl.DEFAULT_FILES), modules
    found = mtl.scan_source(files=modules, root=ROOT)
    assert not found, (
        "dense attention-mask materialization:\n  " +
        "\n  ".join(f"{f['file']}:{f['line']} {f['scope']} -- {f['detail']}"
                    for f in found))


def test_mask_lint_detects_planted_violations(tmp_path):
    p = tmp_path / "planted.py"
    p.write_text(
        "from torch.nn.attention.flex_attention import create_block_mask\n"
        "def build(mm, B, Q, KV):\n"
        "    return create_block_mask(mm, B, None, Q, KV)\n"
        "def make_mod(dense):\n"
        "    def mask_mod(b, h, q_idx, kv_idx):\n"
        "        return dense[b, q_idx, kv_idx]\n"
        "    return mask_mod\n")
    found = mtl.scan_source(files=["planted.py"], root=str(tmp_path))
    assert {f["kind"] for f in found} == {"dense_mask_builder", "mask_mod_reads_dense"}
    assert {f["scope"] for f in found} == {"build", "make_mod.mask_mod"}


def test_allocation_audit_catches_a_dense_mask_however_it_is_spelled():
    """the static half cannot see through helpers; the dynamic half does not care how
    the tensor was built."""
    B, Q, KV = 2, 256, 256

    def sneaky(bound, valid):
        # spelled with no banned identifier anywhere
        j = torch.arange(KV)[None, None, :]
        return (j <= bound[:, :, None]) & valid[:, None, :]

    bound = torch.arange(Q).repeat(B, 1)
    valid = torch.ones(B, KV, dtype=torch.bool)
    with pytest.raises(mtl.DenseMaskViolation, match="over the .* budget"):
        with mtl.AllocationAudit(max_elems=B * Q, raise_on_violation=True):
            sneaky(bound, valid)
