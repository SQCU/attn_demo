# the position-resolved tau measurement (mtp_instrumentation.TauProbe + the mtp_head hook).
#
# what these pin, in order of how badly getting them wrong would poison the result:
#   1. an empty bin is NaN, never a zero. a zero-filled empty bin reads as a perfect
#      prediction and MANUFACTURES the downward-with-position slope the whole measurement
#      exists to test for.
#   2. every cell is normalized by the count INSIDE that (bin, slot) cell, not globally.
#   3. the field reproduces the head's own per-slot loss when summed back up -- i.e. the
#      probe is measuring the objective, not a parallel reimplementation of it.
#   4. the boundary: a clamped t+k is never scored, and the "common" population gives
#      every slot the identical anchor set so a cross-tau slope is not reading the tail.
#   5. the label axis is generic: position is the DEFAULT, not the only, binning, and a
#      caller-supplied [B, T] label tensor bins the same reduction against anything.
#   6. disabled costs nothing (tau_probe is None -> no attribute touched, no allocation).

import os

import pytest
import torch

from conftest import tiny_mtp_config, tiny_mtp_batch, PAD, T, DEPTH, NUM_ANCHORS
from mtp_head import MTPBlockHead
import mtp_instrumentation as mi
import pgptlformer


def _head_and_batch(B=3, real_len=200, seed=0, **cfg_over):
    cfg = tiny_mtp_config(**cfg_over)
    torch.manual_seed(11)
    head = MTPBlockHead(cfg)
    enc, targets, dec_in, _, dec_mask = tiny_mtp_batch(B=B, seed=seed, real_len=real_len)
    hidden = torch.randn(B, T, cfg["dim"])
    kvs = [(torch.randn(B, T, cfg["headcount"], cfg["dim_head"]),
            torch.randn(B, T, cfg["headcount"], cfg["dim_head"]))
           for _ in head.borrow_layers]
    emb = torch.nn.Embedding(cfg["vocab_size"], cfg["dim"])
    unemb = torch.nn.Linear(cfg["dim"], cfg["vocab_size"], bias=False)
    return head, (hidden, dec_in, targets, dec_mask, kvs, emb, unemb)


def _run(head, args, n=1):
    for _ in range(n):
        loss = head(*args)
    return loss


def _probe(head, tmp_path, name="tau.npz", labelings=None, every=1):
    return mi.TauProbe(depth=head.depth, seq_len=T, device="cpu",
                       out_path=str(tmp_path / name), labelings=labelings,
                       every=every, pad_token_id=PAD)


# ---------------------------------------------------------------------------------
# 1 + 2. empty bins are NaN; normalization is per (bin, slot) cell
# ---------------------------------------------------------------------------------

def test_empty_bins_are_nan_not_zero(tmp_path):
    """the decoder row is real for real_len tokens and padding after. every position bin
    that lies entirely in the padding region can never hold an anchor, and its cells must
    come back NaN. if they came back 0.0 they would look like the best predictions in the
    file and would tilt every slope downward."""
    real_len = 100                       # T is 256 in the fixture -> the top ~60% is pad
    head, args = _head_and_batch(real_len=real_len)
    head.tau_probe = _probe(head, tmp_path)
    _run(head, args, n=4)
    head.tau_probe.record(0)
    head.tau_probe.close()

    tau = mi.load_tau(head.tau_probe.out_path)["labels"]["position"]
    import numpy as np
    n = tau["mtp_n"][0, 0]               # [n_bins, K], slotwise population
    ce = tau["mtp_ce"][0, 0]
    nb = tau["n_bins"]
    width = T / nb
    # bins whose whole range is >= real_len cannot hold a valid anchor
    empty = np.array([(b * width) >= real_len for b in range(nb)])
    assert empty.any(), "the fixture no longer produces an all-padding bin; pick a smaller real_len"
    assert (n[empty] == 0).all(), "an all-padding bin collected anchors"
    assert np.isnan(ce[empty]).all(), "an empty bin came back as a number, not NaN"
    # bins that lie wholly inside the real region are populated for every slot. the ONE
    # partially-real bin is deliberately excluded: it is where the t+k boundary bites and
    # its high-k cells are legitimately empty -- see the boundary tests below.
    inside = np.array([((b + 1) * width) <= real_len - head.depth for b in range(nb)])
    assert inside.any()
    assert not np.isnan(ce[inside]).any(), "a fully-populated bin came back NaN"
    assert (n[inside] > 0).all()


def test_cell_normalization_is_per_cell(tmp_path):
    """mean_ce[bin, k] == sum_ce[bin, k] / count[bin, k], with the count of THAT cell.
    a global normalizer would make bins with fewer anchors look better."""
    import numpy as np
    head, args = _head_and_batch()
    head.tau_probe = _probe(head, tmp_path)
    _run(head, args, n=3)
    head.tau_probe.record(0)
    head.tau_probe.close()
    d = mi.load_tau(head.tau_probe.out_path)
    raw, lab = d["raw"], d["labels"]["position"]
    qi = {str(q): i for i, q in enumerate(raw["quantities"])}
    nb = int(raw["label_nbins"][0])
    ce_sum = raw["mtp_acc"][0, qi["ce_sum"], 0, :nb]
    cnt = raw["mtp_acc"][0, qi["count"], 0, :nb]
    ok = cnt > 0
    assert np.allclose(lab["mtp_ce"][0, 0][ok], (ce_sum / np.maximum(cnt, 1e-30))[ok])
    # and the counts genuinely differ between cells, so the distinction is not vacuous
    assert len(np.unique(cnt[ok])) > 1


# ---------------------------------------------------------------------------------
# 3. the field IS the objective, resolved -- not a parallel reimplementation
# ---------------------------------------------------------------------------------

def test_field_sums_back_to_the_heads_own_per_slot_loss(tmp_path):
    """sum over bins of (sum_ce) / sum over bins of (count), per slot, must equal the
    per-slot loss mtp_head.forward computes -- and therefore the weighted scalar it
    returns. this is what makes the field a resolution of the loss rather than a
    second, differently-masked measurement of something adjacent."""
    import numpy as np
    head, args = _head_and_batch(B=4)
    head.tau_probe = _probe(head, tmp_path)
    torch.manual_seed(7)
    loss = head(*args)
    head.tau_probe.record(0)
    head.tau_probe.close()

    d = mi.load_tau(head.tau_probe.out_path)
    raw = d["raw"]
    qi = {str(q): i for i, q in enumerate(raw["quantities"])}
    pi = {str(p): i for i, p in enumerate(raw["populations"])}
    ce_sum = raw["mtp_acc"][0, qi["ce_sum"], pi["slotwise"]].sum(axis=0)   # [K]
    cnt = raw["mtp_acc"][0, qi["count"], pi["slotwise"]].sum(axis=0)       # [K]
    per_slot = ce_sum / np.maximum(cnt, 1.0)
    w = head.slot_weights.numpy()
    assert np.isfinite(per_slot).all()
    assert abs(float((w * per_slot).sum()) - float(loss)) < 1e-4, \
        f"probe reconstructs {float((w*per_slot).sum()):.6f}, head returned {float(loss):.6f}"


def test_disabled_probe_does_not_change_the_loss(tmp_path):
    """attaching the probe must not perturb the objective by a single ulp: it is a
    measurement, it runs under no_grad, and it consumes detached tensors."""
    head, args = _head_and_batch(B=3)
    torch.manual_seed(3)
    a = float(head(*args))
    head.tau_probe = _probe(head, tmp_path)
    torch.manual_seed(3)
    b = float(head(*args))
    assert a == b, f"the probe changed the loss: {a!r} vs {b!r}"
    head.tau_probe.close()


def test_disabled_is_zero_not_cheap():
    """with no probe attached the head must never touch the attribute beyond one identity
    test. asserted structurally: a probe object that raises on every method still lets a
    forward through when it is not attached, and blows up the moment it is."""
    head, args = _head_and_batch()
    assert head.tau_probe is None
    head(*args)                                   # fine

    class Landmine:
        def __getattr__(self, k):
            raise AssertionError(f"the head touched the probe ({k}) on a disabled path")
    head.tau_probe = Landmine()
    with pytest.raises(AssertionError):
        head(*args)


# ---------------------------------------------------------------------------------
# 4. the boundary
# ---------------------------------------------------------------------------------

def test_clamped_targets_are_never_scored(tmp_path):
    """an anchor at t with t+k past the end of the real sequence has its gather index
    CLAMPED by the head (static shapes) and then killed by `valid`. the probe must count
    zero such cells: a clamped cell scores a fabricated target and, being at the tail,
    would fake a slope exactly where the hypothesis predicts one."""
    import numpy as np
    real_len = 120
    head, args = _head_and_batch(real_len=real_len, B=4)
    head.tau_probe = _probe(head, tmp_path)
    _run(head, args, n=6)
    head.tau_probe.record(0)
    head.tau_probe.close()
    raw = mi.load_tau(head.tau_probe.out_path)["raw"]
    qi = {str(q): i for i, q in enumerate(raw["quantities"])}
    pi = {str(p): i for i, p in enumerate(raw["populations"])}
    cnt = raw["mtp_acc"][0, qi["count"], pi["slotwise"]]     # [n_bins, K]
    nb = cnt.shape[0]
    width = T / nb
    # any bin starting at or past real_len - 1 holds no anchor with a valid target at all
    for b in range(nb):
        if b * width >= real_len:
            assert cnt[b].sum() == 0, f"bin {b} lies in padding but scored {cnt[b]} cells"


def test_common_population_gives_every_slot_the_same_anchor_set(tmp_path):
    """the "common" population exists so that a slope compared ACROSS tau is not reading
    the boundary. under it, every slot in a bin must see the identical number of anchors;
    under "slotwise" the tail bin must NOT (which is the artifact, demonstrated rather
    than asserted away)."""
    import numpy as np
    real_len = 200
    head, args = _head_and_batch(real_len=real_len, B=4)
    head.tau_probe = _probe(head, tmp_path)
    _run(head, args, n=6)
    head.tau_probe.record(0)
    head.tau_probe.close()
    raw = mi.load_tau(head.tau_probe.out_path)["raw"]
    qi = {str(q): i for i, q in enumerate(raw["quantities"])}
    pi = {str(p): i for i, p in enumerate(raw["populations"])}
    common = raw["mtp_acc"][0, qi["count"], pi["common"]]
    slotwise = raw["mtp_acc"][0, qi["count"], pi["slotwise"]]
    live = common.sum(axis=1) > 0
    assert live.any()
    for b in np.nonzero(live)[0]:
        assert len(set(common[b].tolist())) == 1, \
            f"common population bin {b} has per-slot counts {common[b]}"
    # the last live bin under slotwise is where the clamp bites, and it must bite
    tail = int(np.nonzero(slotwise.sum(axis=1) > 0)[0].max())
    assert len(set(slotwise[tail].tolist())) > 1, \
        ("the slotwise tail bin has equal counts across slots, so this fixture no longer "
         "exercises the boundary the common population exists to remove")
    assert slotwise[tail][0] >= slotwise[tail][-1]


# ---------------------------------------------------------------------------------
# 5. the label axis is generic
# ---------------------------------------------------------------------------------

def test_position_is_the_default_labeling():
    labs = mi.default_tau_labelings()
    assert [l.name for l in labs] == ["position"]
    assert labs[0].where == "anchor"
    assert labs[0].n_bins == mi.TAU_DEFAULT_BINS


def test_supplied_label_tensor_bins_the_same_reduction(tmp_path):
    """a caller-supplied [B, T] label reproduces the position binning exactly when it IS
    the position binning -- which is the check that the generic path and the default path
    are one path."""
    import numpy as np
    head, args = _head_and_batch(B=3)
    B = args[0].shape[0]
    nb = 8
    pos_bins = (torch.arange(T) * nb) // T
    labs = [mi.TauLabeling("position", nb, "anchor"),
            mi.TauLabeling("handrolled", nb, "anchor")]
    head.tau_probe = _probe(head, tmp_path, labelings=labs)
    head.tau_probe.set_labels({"handrolled": pos_bins[None, :].expand(B, T).contiguous()})
    torch.manual_seed(5)
    _run(head, args, n=2)
    head.tau_probe.record(0)
    head.tau_probe.close()
    d = mi.load_tau(head.tau_probe.out_path)["labels"]
    a, b = d["position"], d["handrolled"]
    assert np.array_equal(a["mtp_n"], b["mtp_n"])
    ok = a["mtp_n"] > 0
    assert np.allclose(a["mtp_ce"][ok], b["mtp_ce"][ok])


def test_target_side_labeling_shifts_by_the_slot(tmp_path):
    """a "target" labeling reads the label at t+k, so a cell's bin depends on k as well
    as on t. with a label that IS the position, the target-side histogram must be the
    anchor-side one shifted forward -- the property the cross-modal form of the
    hypothesis needs ("modality of the target", not of the anchor)."""
    import numpy as np
    nb = T                                    # one bin per position: the shift is exact
    labs = [mi.TauLabeling("at_anchor", nb, "anchor"),
            mi.TauLabeling("at_target", nb, "target")]
    head, args = _head_and_batch(B=2, real_len=150)
    B = args[0].shape[0]
    head.tau_probe = _probe(head, tmp_path, labelings=labs)
    ident = torch.arange(T)[None, :].expand(B, T).contiguous()
    head.tau_probe.set_labels({"at_anchor": ident, "at_target": ident})
    torch.manual_seed(2)
    _run(head, args, n=1)
    head.tau_probe.record(0)
    head.tau_probe.close()
    d = mi.load_tau(head.tau_probe.out_path)["labels"]
    na = d["at_anchor"]["mtp_n"][0, 0]        # [T, K]
    nt = d["at_target"]["mtp_n"][0, 0]
    for k in range(head.depth):
        shift = k + 1
        assert np.array_equal(nt[shift:, k], na[:T - shift, k]), \
            f"slot k={k} target-side bins are not the anchor-side bins shifted by {shift}"
        assert nt[:shift, k].sum() == 0


def test_unset_label_is_refused_not_silently_binned(tmp_path):
    head, args = _head_and_batch()
    head.tau_probe = _probe(head, tmp_path,
                            labelings=[mi.TauLabeling("modality", 2, "anchor")])
    with pytest.raises(AssertionError, match="no .B, T. tensor"):
        _run(head, args)


def test_position_label_cannot_be_supplied(tmp_path):
    head, _ = _head_and_batch()
    p = _probe(head, tmp_path)
    with pytest.raises(AssertionError, match="synthesized"):
        p.set_labels({"position": torch.zeros(1, T, dtype=torch.long)})


# ---------------------------------------------------------------------------------
# the control: the trunk's own CE on the same axis, on BOTH arms
# ---------------------------------------------------------------------------------

def test_main_control_matches_a_plain_per_position_ce(tmp_path):
    import numpy as np
    B, V, nb = 3, PAD + 2, 8
    torch.manual_seed(4)
    logits = torch.randn(B, T, V)
    targets = torch.randint(0, 30, (B, T))
    targets[:, 100:] = PAD
    p = mi.TauProbe(depth=DEPTH, seq_len=T, device="cpu",
                    out_path=str(tmp_path / "m.npz"),
                    labelings=[mi.TauLabeling("position", nb, "anchor")],
                    pad_token_id=PAD)
    p.observe_main(logits, targets)
    p.record(0)
    p.close()
    lab = mi.load_tau(p.out_path)["labels"]["position"]

    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), targets.reshape(-1), reduction="none").view(B, T)
    keep = targets != PAD
    width = T // nb
    for b in range(nb):
        sl = slice(b * width, (b + 1) * width)
        m = keep[:, sl]
        if m.sum() == 0:
            assert np.isnan(lab["main_ce"][0, b])
        else:
            want = float((ce[:, sl] * m).sum() / m.sum())
            assert abs(lab["main_ce"][0, b] - want) < 1e-4


def test_control_runs_on_a_model_with_no_mtp_head(tmp_path):
    """the control has to exist on the BASE arm, which has no head at all -- that is the
    whole point of it. this is the base arm's only path into the file."""
    import numpy as np
    from conftest import tiny_t5_config, build
    cfg = tiny_t5_config(vocab_size=64, training_seqlen=16)
    model = build(cfg)
    assert model.mtp_head is None
    B, L = 2, 16
    x = torch.randint(0, 50, (B, L))
    tgt = torch.randint(0, 50, (B, L))
    dec_in = torch.roll(tgt, 1, dims=1)
    dec_in[:, 0] = cfg["pad_token_id"]
    logits, _, _ = model(input_ids=x, decoder_input_ids=dec_in, targets=tgt,
                         encoder_padding_mask=torch.ones_like(x, dtype=torch.bool),
                         decoder_padding_mask=dec_in != cfg["pad_token_id"],
                         return_logits=True)
    p = mi.TauProbe(depth=4, seq_len=L, device="cpu", out_path=str(tmp_path / "b.npz"),
                    labelings=[mi.TauLabeling("position", 4, "anchor")],
                    pad_token_id=cfg["pad_token_id"])
    p.observe_main(logits, tgt)
    p.record(0)
    p.close()
    lab = mi.load_tau(p.out_path)["labels"]["position"]
    assert np.isfinite(lab["main_ce"][0]).all()
    assert np.isnan(lab["mtp_ce"]).all(), "an arm with no head produced MTP cells"


# ---------------------------------------------------------------------------------
# accumulation and the interval gate
# ---------------------------------------------------------------------------------

def test_record_accumulates_over_the_interval_and_resets(tmp_path):
    import numpy as np
    head, args = _head_and_batch(B=2)
    head.tau_probe = _probe(head, tmp_path, every=3)
    for i in range(6):
        torch.manual_seed(100 + i)
        head(*args)
        head.tau_probe.record(i)
    head.tau_probe.close()
    raw = mi.load_tau(head.tau_probe.out_path)["raw"]
    # every==3 over i in 0..5 records at 0 and 3; the record at 3 covers batches 1,2,3.
    assert raw["step"].tolist() == [0, 3]
    assert raw["n_mtp_batches"].tolist() == [1, 3]
    qi = {str(q): i for i, q in enumerate(raw["quantities"])}
    c0 = raw["mtp_acc"][0, qi["count"]].sum()
    c1 = raw["mtp_acc"][1, qi["count"]].sum()
    assert c1 > c0, "the second record did not accumulate three batches"


# ---------------------------------------------------------------------------------
# the analysis: it has to be able to SAY YES and it has to be able to SAY NO
# ---------------------------------------------------------------------------------
#
# a measurement whose analysis cannot report a negative is not a measurement. these two
# tests drive analyze_grad_groups.tau_report over synthetic fields with a KNOWN
# tau-dependence and pin that the verdict follows the data in both directions.

def _synthetic_tau(path, slope_per_tok, tau_gain, records=20, seed=0, B=8, A=64,
                   nb=16, K=DEPTH, seq_len=T, real_len=None):
    """a tau field with CE = base + slope*(1 + tau_gain*(k-1))*t + noise.

    tau_gain == 0 is the FALSIFYING shape: a real position slope that is identical at
    every tau, i.e. "later positions are easier", which is not the claim.
    tau_gain > 0 is the CONFIRMING shape: the slope steepens with tau."""
    real_len = real_len or (seq_len - 60)
    g = torch.Generator().manual_seed(seed)
    p = mi.TauProbe(depth=K, seq_len=seq_len, device="cpu", out_path=path,
                    labelings=[mi.TauLabeling("position", nb, "anchor")], pad_token_id=PAD)
    V = 32
    kk = torch.arange(1, K + 1).float()
    for r in range(records):
        anchors = torch.randint(1, real_len, (B, A), generator=g)
        pos = anchors[:, :, None] + torch.arange(1, K + 1)
        valid = pos < real_len
        ce = (4.0 + slope_per_tok * (1 + tau_gain * (kk - 1))[None, None, :]
              * anchors[:, :, None].float() + 0.5 * torch.randn(B, A, K, generator=g))
        p.observe_mtp(ce=ce, valid=valid,
                      logits=torch.randn(B, A * K, V, generator=g),
                      targets=torch.randint(0, V, (B, A * K), generator=g),
                      anchors=anchors, target_pos=pos.reshape(B, A * K), seq_len=seq_len)
        p.observe_main(torch.randn(2, seq_len, V, generator=g),
                       torch.randint(0, V, (2, seq_len), generator=g))
        p.record(r)
    p.close()
    return path


def test_analysis_reports_the_confirming_signature(tmp_path, capsys):
    import analyze_grad_groups as ag
    _synthetic_tau(str(tmp_path / "c.npz"), -0.001, 1.0, seed=5)
    ag.tau_report([str(tmp_path / "c.npz")], ["steepening"])
    out = capsys.readouterr().out
    assert "STEEPENS with tau (consistent with the mechanism)" in out
    assert "NOT RESOLVED" not in out.split("[common]")[1].split("[control]")[0]


def test_analysis_reports_the_falsifying_signature(tmp_path, capsys):
    """a REAL position slope that does not depend on tau must be reported as
    unresolved, not as a confirmation. this is the failure mode the whole design is
    arranged against: the generic 'later positions are easier' effect wearing the
    hypothesis' clothes."""
    import analyze_grad_groups as ag
    _synthetic_tau(str(tmp_path / "f.npz"), -0.001, 0.0, seed=1)
    ag.tau_report([str(tmp_path / "f.npz")], ["flat-in-tau"])
    out = capsys.readouterr().out
    common = out.split("[common]")[1].split("[control]")[0]
    assert "NOT RESOLVED" in common
    assert "STEEPENS" not in common
    # the position slope itself is real and must still be reported as such
    assert "-0.1" in common, "the flat-in-tau arm still has a genuine position slope"


def test_analysis_always_states_a_sensitivity(tmp_path, capsys):
    """whether or not anything is found, the report must say what effect size the run
    could have resolved. an absent signature is only informative with that number."""
    import analyze_grad_groups as ag
    _synthetic_tau(str(tmp_path / "s.npz"), 0.0, 0.0, seed=2)
    ag.tau_report([str(tmp_path / "s.npz")], ["null"])
    out = capsys.readouterr().out
    assert out.count("sensitivity: this run resolves") >= 2   # one per population
    assert "NOT RESOLVED" in out


def test_analysis_handles_an_arm_with_no_head(tmp_path, capsys):
    import analyze_grad_groups as ag
    V, L = 32, 64
    p = mi.TauProbe(depth=4, seq_len=L, device="cpu", out_path=str(tmp_path / "b.npz"),
                    labelings=[mi.TauLabeling("position", 8, "anchor")], pad_token_id=PAD)
    for r in range(6):
        p.observe_main(torch.randn(2, L, V), torch.randint(0, V, (2, L)))
        p.record(r)
    p.close()
    ag.tau_report([str(tmp_path / "b.npz")], ["base"])
    out = capsys.readouterr().out
    assert "no MTP cells in this file" in out
    assert "[control] trunk main CE" in out


def test_out_of_range_labels_go_to_an_overflow_bin_not_bin_zero(tmp_path):
    """the interleaved format spells "tail / padding / not applicable" as -1. clamping
    that into bin 0 would pour every such token into the FIRST position bin, which is the
    bin a position slope is measured from -- a silent, direction-setting corruption.
    out-of-range labels must land in a dedicated overflow cell that no mean or slope
    ever sees."""
    import numpy as np
    head, args = _head_and_batch(B=3, real_len=150)
    B = args[0].shape[0]
    nb = 4
    # label = -1 for the first half of the sequence, 0..nb-1 after it. clamping would put
    # every one of those -1s into bin 0.
    lab = torch.full((T,), -1, dtype=torch.long)
    lab[T // 2:] = torch.arange(T - T // 2) % nb
    head.tau_probe = _probe(head, tmp_path,
                            labelings=[mi.TauLabeling("sparse", nb, "anchor")])
    head.tau_probe.set_labels({"sparse": lab[None, :].expand(B, T).contiguous()})
    torch.manual_seed(9)
    _run(head, args, n=3)
    head.tau_probe.record(0)
    head.tau_probe.close()
    d = mi.load_tau(head.tau_probe.out_path)["labels"]["sparse"]
    n = d["mtp_n"][0, 0]
    oob = d["oob_mtp_n"][0, 0]
    assert oob.sum() > 0, "no anchor landed on a -1 label; the fixture stopped testing this"
    # every in-range bin holds a comparable share; bin 0 is not a landfill
    assert n.sum() > 0
    share = n[0].sum() / n.sum()
    assert share < 0.45, f"bin 0 holds {share:.2f} of all cells -- the -1s were clamped into it"


# ---------------------------------------------------------------------------------
# the runner: representation-agnostic, and it has to stay that way
# ---------------------------------------------------------------------------------
#
# measure_tau used to build its own batches out of a specific token packing. it does not
# any more: the seam is a batch iterator the caller supplies, and the contract is four
# keys. these pin that the contract is honoured and that nothing in the runner knows what
# a token means -- the batches below are random ids with no representation at all.

def _tau_batches(cfg, n, B=2, labels=None, seed=0):
    T, pad, V = cfg["training_seqlen"], cfg["pad_token_id"], cfg["vocab_size"]
    g = torch.Generator().manual_seed(seed)
    real = T - 12
    for _ in range(n):
        targets = torch.full((B, T), pad, dtype=torch.long)
        targets[:, :real] = torch.randint(0, 50, (B, real), generator=g)
        dec_in = torch.roll(targets, 1, dims=1)
        dec_in[:, 0] = pad
        batch = {"enc_ids": torch.randint(0, 50, (B, 24), generator=g),
                 "dec_in": dec_in, "targets": targets}
        if labels is not None:
            batch["labels"] = {k: v[None, :].expand(B, T).contiguous()
                               for k, v in labels.items()}
        yield batch


def test_runner_drives_both_the_head_field_and_the_control(tmp_path):
    import numpy as np
    import measure_tau as mt
    from conftest import build
    cfg = tiny_mtp_config("dense")
    model = build(cfg).eval()
    probe = mt.build_probe(model, cfg, "cpu", str(tmp_path / "r.npz"), n_bins=8)
    assert model.mtp_head.tau_probe is probe
    n = mt.run_probe(model, _tau_batches(cfg, 5), probe, cfg, device="cpu")
    assert n == 5
    d = mi.load_tau(probe.out_path)["labels"]["position"]
    assert d["mtp_n"].shape[0] == 5, "one record per batch is what the error bar is over"
    assert d["mtp_n"].sum() > 0, "the head never observed itself"
    assert np.isfinite(d["main_ce"]).any(), "the control never ran"


def test_runner_needs_no_head_for_the_control(tmp_path):
    """the base arm. the runner must not require an MTP head to produce the control --
    that is the arm the control exists to be compared against."""
    import numpy as np
    import measure_tau as mt
    from conftest import tiny_t5_config, build
    cfg = tiny_t5_config(training_seqlen=32, vocab_size=64)
    model = build(cfg).eval()
    assert model.mtp_head is None
    probe = mt.build_probe(model, cfg, "cpu", str(tmp_path / "b.npz"), n_bins=4)
    mt.run_probe(model, _tau_batches(cfg, 3), probe, cfg, device="cpu")
    d = mi.load_tau(probe.out_path)["labels"]["position"]
    assert np.isfinite(d["main_ce"]).any()
    assert np.isnan(d["mtp_ce"]).all()


def test_runner_passes_caller_labels_through(tmp_path):
    """a supplied [B, T] label reaches the probe and bins the field. this is the seam the
    cross-modal form of the hypothesis plugs into -- modality of the anchor, modality of
    the target, segment id, distance since the last switch -- and it must not require the
    runner to know anything about them."""
    import numpy as np
    import measure_tau as mt
    from conftest import build
    cfg = tiny_mtp_config("dense")
    T = cfg["training_seqlen"]
    labs = [mi.TauLabeling(mi.TAU_POSITION, 8, "anchor"),
            mi.TauLabeling("alternating", 2, "anchor")]
    model = build(cfg).eval()
    probe = mt.build_probe(model, cfg, "cpu", str(tmp_path / "l.npz"), labelings=labs)
    alt = torch.arange(T) % 2
    mt.run_probe(model, _tau_batches(cfg, 4, labels={"alternating": alt}), probe, cfg,
                 device="cpu")
    d = mi.load_tau(probe.out_path)["labels"]
    assert set(d) == {"position", "alternating"}
    n = d["alternating"]["mtp_n"]
    assert (n.sum(axis=(0, 1, 3)) > 0).all(), "one of the two label values never binned"
    # the two axes see the SAME cells, differently grouped
    assert abs(n.sum() - d["position"]["mtp_n"].sum()) < 1e-6
