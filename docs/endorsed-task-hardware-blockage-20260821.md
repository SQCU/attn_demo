# Endorsed-task hardware blockage, 2026-08-21

The endorsed training task (log-uniform 64-1024 sampled budget over
unbudgeted dragon+text documents, batch 128) currently cannot run on any
available node, for complementary reasons measured today:

- ws-1/ws-2 (Ubuntu 26.04, RTX 5090 31.36 GiB): the task allocates
  27.7 GiB and then requests 4.5 GiB more — about 32.2 GiB peak, over
  physical capacity even with zero fragmentation and an otherwise empty
  card.  The 128-point-mass budget era masked this by shrinking
  documents about tenfold.
- ws-3/ws-4 (Ubuntu 24.04, RTX PRO 6000 96 GiB): the dc_attention
  native sm120 binary requires GLIBC_2.43 (it was built on the 26.04
  nodes); Ubuntu 24.04 ships 2.39.  The package's committed-source JIT
  rebuild cannot reproduce it because the wheel omits the
  `generated/gemm_grouped/120/*.generated.cu` CUTLASS sources its own
  build registry references.

Additional finding for the package owner: `FP32MasterAdamW.__init__`
binds the NVFP4 selfopt extension unconditionally via
`make_fused_optimizer_epilogue_state`, so even the `sit_bf16_portable`
execution recipe hard-requires the sm120 native library.  The portable
recipe is not portable; no configuration reaches this bind.

Unblocking requires exactly one of:

1. a dc_attention wheel built against glibc <= 2.39 (or manylinux), or
   with the generated CUTLASS sources included so the JIT path works —
   one rebuild unlocks four 96 GiB accelerators;
2. a 26.04-userland container on ws-3/ws-4 (lxd present, sudo
   available) — heavier, node-local, repeatable;
3. an explicitly endorsed smaller physical microbatch for 31.36 GiB
   cards — a user decision, not an operator default.
