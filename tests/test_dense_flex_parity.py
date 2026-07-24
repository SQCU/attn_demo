# numerical parity of the two surviving arms: masked SDPA vs flex_attention + BlockMask.
# fp32 on cpu, forward loss AND backward gradients, at a stated tolerance.
#
# this is the test the "EXACTLY parity-matched (fp32 grads to 7 decimals)" claim in the
# readme referred to and which did not exist in the repo. it exists now and it runs here.
#
# tolerance: the two arms perform the same reductions in a different ORDER (SDPA's
# fused tiling vs flex's block-sparse tiling), so fp32 associativity gives ~1e-6
# relative. we assert 2e-5 absolute on the loss and 2e-5 max-abs on every gradient,
# which is ~4 orders below the gradient magnitudes involved (printed by the test).

import torch

from conftest import tiny_mtp_config, tiny_mtp_batch
import pgptlformer


def _build(impl, seed=0):
    torch.manual_seed(seed)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config(impl))
    # the trunk unembed and the head's attention gate are BOTH zero-init, which makes the
    # head an exact identity and the loss exactly log(vocab) -- a parity test against a
    # constant proves nothing. give them real values so attention actually contributes.
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        model.mtp_head.own_layer.attn_gate.fill_(0.7)
        for layer in model.mtp_head.borrowed:
            layer.attn_gate.fill_(0.5)
            layer.denseproj_out.weight.normal_(0, 0.02)
        model.mtp_head.own_layer.denseproj_out.weight.normal_(0, 0.02)
    return model


def _run(impl, seed=0, batch_seed=3):
    model = _build(impl, seed)
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=batch_seed, real_len=200)
    # both arms must anchor the SAME positions: anchor selection is now a random
    # subsample, so seed immediately before the forward.
    torch.manual_seed(1234)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                         encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                         return_logits=False, return_zloss=False)
    losses.total().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
             if p.grad is not None}
    return losses.main.detach(), losses.aux["mtp"][0].detach(), grads


def test_dense_flex_loss_and_gradient_parity():
    d_main, d_mtp, d_grads = _run("dense")
    f_main, f_mtp, f_grads = _run("flex")

    assert torch.allclose(d_main, f_main, atol=2e-5, rtol=0), \
        f"main loss dense={d_main.item():.9f} flex={f_main.item():.9f}"
    assert torch.allclose(d_mtp, f_mtp, atol=2e-5, rtol=0), \
        f"mtp loss dense={d_mtp.item():.9f} flex={f_mtp.item():.9f}"
    # the mtp loss must not be the degenerate log(vocab) constant, or this proves nothing
    assert abs(d_mtp.item() - torch.log(torch.tensor(64.0)).item()) > 1e-3, \
        "mtp loss is still the zero-init constant; the parity test is vacuous"

    assert set(d_grads) == set(f_grads)
    worst_name, worst = None, 0.0
    for n in d_grads:
        diff = (d_grads[n] - f_grads[n]).abs().max().item()
        if diff > worst:
            worst_name, worst = n, diff
    scale = max(g.abs().max().item() for g in d_grads.values())
    print(f"\nmax |grad_dense - grad_flex| = {worst:.3e} at {worst_name}; "
          f"largest gradient magnitude = {scale:.3e}")
    assert worst < 2e-5, f"gradient parity broken at {worst_name}: {worst:.3e}"
    # every parameter the head touches must actually HAVE a gradient in both arms --
    # a silently-skipped head layer would pass an allclose over an empty intersection.
    head_params = [n for n in d_grads if n.startswith("mtp_head.")]
    assert len(head_params) > 20, f"only {len(head_params)} head params got gradient"
    for n in head_params:
        assert d_grads[n].abs().sum() > 0, f"{n} received a zero gradient in the dense arm"


def test_borrowed_trunk_blocks_receive_mtp_gradient():
    """the borrow layers are the reason this experiment exists: MTP gradient reaches the
    trunk's attention through them. if it did not, the study would be measuring nothing."""
    model = _build("flex")
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=5, real_len=200)
    torch.manual_seed(99)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                         encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                         return_logits=False, return_zloss=False)
    # backward the MTP term ALONE: whatever gets gradient is what MTP touches.
    losses.aux["mtp"][0].backward()
    borrowed = set(model.mtp_head.borrow_layers)
    touched = set()
    for n, p in model.decoder.named_parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            touched.add(int(n.split(".", 1)[0]))
    assert borrowed <= touched, \
        f"MTP gradient did not reach borrowed decoder blocks {borrowed - touched}"
