"""shared fixtures for the attn_demo test suite.

run with:  uv run python -m pytest tests -q
(or, on a machine with no cuda at all, any cpu torch works -- nothing here needs a gpu.)

the point of this directory is the thing this repo has historically been short of: an
instrument that is itself checked. every test here runs a real forward pass and asserts on
real numbers, not on the absence of an exception.
"""
import os
import pathlib
import sys

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# tests/test_flex_masks.py and tests/test_lints.py need nothing from this file beyond the
# path insert above -- they exercise flex_masks.py and the two lints, which import only
# torch, ast, json and os and know about no model at all. that is the point of them, and
# it is why they can be read (and run) standalone.


def tiny_config(**overrides):
    """the smallest config that exercises every branch. dim_head*headcount == dim.

    every key of MODEL_CONFIG_SCHEMA is stated, at the value the fixture was already
    getting implicitly, and assert_schema_complete() below pins that. a fixture that is
    not a legal config is a fixture that can pass while every shipped file fails."""
    cfg = {
        "vocab_size": 64,
        "num_layers": 2,
        "dim": 32,
        "dim_head": 8,
        "headcount": 4,
        "ff_mult": 4,
        "training_seqlen": 16,
        "layerwisenorm": "rmsnorm",
        "qknorm": "dynamic_shape_rmsnorm",
        "lambda": True,
        "is_t5": False,
        "attention_deux": False,
        "attention_deux_norm": "none",
        "attn_gate": "none",
        "rotary_embedding_base": 1000,
    }
    cfg.update(overrides)
    return cfg


def tiny_t5_config(**overrides):
    cfg = tiny_config(
        is_t5=True,
        pad_token_id=60,
        eos_token_id=61,
        mask_token_start_id=62,
    )
    cfg.update(overrides)
    return cfg


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(1337)
    torch.use_deterministic_algorithms(False)
    yield


def build(config, seed=1337):
    """seeded construction, so two models with the same seed have identical weights."""
    import pgptlformer
    torch.manual_seed(seed)
    return pgptlformer.PGPT_Lformer(config)


def ar_batch(batch=2, seqlen=16, vocab=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seqlen), generator=g)
    y = torch.randint(0, vocab, (batch, seqlen), generator=g)
    mask = torch.ones(batch, seqlen, dtype=torch.bool)
    return x, y, mask


def assert_schema_complete(cfg):
    """the fixtures above must be legal shipped configs, not merely configs the model
    happens to accept. tests/test_config_schema.py calls this on both of them."""
    from config_utils import validate_model_config
    return validate_model_config(dict(cfg), where="conftest fixture")


# =========================================================================================
# MTP fixtures (fork-only)
# =========================================================================================
# these are DELIBERATELY not named tiny_config/tiny_batch. the fork's conftest used those
# names with an incompatible signature -- tiny_config(**mtp_over) against the
# trunk's tiny_config(**overrides) -- so merging the two files by overwriting would have
# silently broken every trunk test that builds a fixture, or vice versa depending on which
# definition landed last. one name, one meaning.
#
# shapes are inherited from when A*K and T had to be multiples of the 128 flex tile.
# that constraint is gone with the flex arm; the numbers are kept because every pinned
# expectation in the suite is written against them and re-deriving them buys nothing.

VOCAB = 64
PAD = 60
T = 256
NUM_ANCHORS = 64
DEPTH = 4        # A*K = 256
Z_COEF = 5e-5    # the objective's z weight; rides in model config, not a total() arg


def tiny_mtp_config(**mtp_over):
    """a t5 config carrying an `mtp` block. every trunk schema key is stated explicitly,
    same as tiny_config, so this is a legal shipped config under the fork schema."""
    mtp = dict(depth=DEPTH, alpha=0.2, slot_decay_gamma=2.0, own_window=16,
               borrow_layers=[1, 3], num_anchors=NUM_ANCHORS)
    mtp.update(mtp_over)
    return {
        "vocab_size": VOCAB,
        "num_layers": 4,
        "dim": 32,
        "dim_head": 8,
        "headcount": 4,
        "ff_mult": 2,
        "training_seqlen": T,
        "layerwisenorm": "rmsnorm",
        "qknorm": "dynamic_shape_rmsnorm",
        "lambda": True,
        "is_t5": True,
        "attention_deux": False,
        "attention_deux_norm": "none",
        "attn_gate": "none",
        "rotary_embedding_base": 1000,
        "pad_token_id": PAD,
        "eos_token_id": PAD - 1,
        "mask_token_start_id": PAD - 2,
        "z_loss_coefficient": Z_COEF,
        "mtp": mtp,
    }


def tiny_mtp_batch(B=2, seed=0, real_len=200, enc_len=32):
    """(enc, targets, decoder_inputs, enc_mask, dec_mask) in the trainer's paired-mode
    convention: targets right-padded, decoder inputs = roll(targets, 1) with a pad at 0."""
    g = torch.Generator().manual_seed(seed)
    enc = torch.full((B, enc_len), PAD, dtype=torch.long)
    enc[:, :enc_len // 2] = torch.randint(0, 50, (B, enc_len // 2), generator=g)
    targets = torch.full((B, T), PAD, dtype=torch.long)
    targets[:, :real_len] = torch.randint(0, 50, (B, real_len), generator=g)
    dec_in = torch.roll(targets, shifts=1, dims=1)
    dec_in[:, 0] = PAD
    return enc, targets, dec_in, (enc != PAD), (dec_in != PAD)


@pytest.fixture
def cfg_mtp():
    """THE mtp config. there used to be cfg_mtp and cfg_flex; the head has one
    attention implementation, so it has one fixture."""
    return tiny_mtp_config()


def assert_forward_outputs_equal(a, b, exact=True, atol=1e-5):
    """compare two (logits, LossBundle, loss_per_sequence) returns elementwise.

    element 1 is a LossBundle, not a tensor, so `torch.equal` cannot be mapped blindly
    over the tuple. comparing it means comparing `main` AND every aux term AND its weight
    -- an aux weight that silently differs is exactly the bug LossBundle exists to prevent,
    so a comparison helper that ignored weights would be no help at all."""
    import pgptlformer

    def cmp(lhs, rhs, what):
        if lhs is None or rhs is None:
            assert lhs is None and rhs is None, what
        elif exact:
            assert torch.equal(lhs, rhs), what
        else:
            assert torch.allclose(lhs, rhs, atol=atol), what

    assert len(a) == len(b) == 3
    for i, (lhs, rhs) in enumerate(zip(a, b)):
        if isinstance(lhs, pgptlformer.LossBundle):
            assert isinstance(rhs, pgptlformer.LossBundle)
            cmp(lhs.main, rhs.main, "LossBundle.main")
            assert set(lhs.aux) == set(rhs.aux), (sorted(lhs.aux), sorted(rhs.aux))
            for name in lhs.aux:
                lterm, lw = lhs.aux[name]
                rterm, rw = rhs.aux[name]
                cmp(lterm, rterm, f"aux[{name!r}] term")
                assert lw == rw, f"aux[{name!r}] weight {lw} != {rw}"
            cmp(lhs.total(), rhs.total(), "LossBundle.total()")
        else:
            cmp(lhs, rhs, f"element {i}")
