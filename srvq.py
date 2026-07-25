# srvq.py -- support-conditioned residual vector quantization, as the CANONICAL tokenizer
# for the tinystories->latex-raster study.
#
# ============================================================================================
# PROVENANCE
# ============================================================================================
# This is a port of `SupportConditionedRVQ` from
#     /Users/mdot/dox/experiments/iji-arm-port/iji_model/model.py  (class at ~line 121)
# with its `ChannelConfig` (iji_model/config.py) and the srvq-v1 channel config
# (iji_model/configs/models/srvq-v1.json).  The design statement quoted from that module's
# docstring, which this port preserves:
#
#     "every round obtains fresh, normalized queries from the complete source support and
#      prior-round codes.  It never represents refinement by repeatedly subtracting
#      low-precision vectors from one latent.
#      Slots in one round are independent and execute together.  Round r may consume only
#      source support and explicitly-present codes from rounds < r.  This is a strict
#      round-causal dependency, not bidirectional attention and not a sentinel encoded in a
#      tensor payload."
#
# It is NOT subtractive residual VQ.  If you find yourself writing `latent = latent -
# selected`, you have reverted the thing this module exists to be.
#
# WHAT WAS KEPT, EXACTLY
#   * round-causal structure: round r cross-attends to the full support and to the code
#     vectors of rounds < r only.  tests/test_srvq.py asserts this by perturbation.
#   * slots within a round are independent and computed in one batched op.
#     code_count == slots * rounds.
#   * per round: slot queries + round embedding -> cross-attend support (masked by
#     source presence) -> cross-attend prior code vectors (masked by code presence) ->
#     norm -> SwiGLU FF -> project to code_dimension -> norm.
#   * selection score `2*q.table - ||table||^2` (nearest neighbour up to a constant that is
#     identical across k for a fixed q, so argmax of this == argmin of ||q - table||^2),
#     with an optional additive `code_bias` for `categorical` selection.
#   * argmax / multinomial / teacher-forced selection.
#   * straight-through: `code_query + (selected - code_query).detach()`.
#   * codebook_loss = ||selected - sg(q)||^2, commitment_loss = ||q - sg(selected)||^2,
#     both masked by presence and normalized by (present count * code_dimension).
#   * the presence prefix: an explicit variable code-depth curriculum drawn from
#     `prefix_depth_probabilities`.  This is the progressive/scalable property.
#   * codebook init normal(std=code_dimension**-0.5); slot/round embeddings normal(std=
#     width**-0.5).
#
# WHAT WAS CHANGED, AND WHY (every deviation is deliberate and config-visible)
#   1. `nn.MultiheadAttention` -> an explicit q/kv projection + F.scaled_dot_product_attention.
#      Mathematically the same thing for bias=False, dropout=0.0, batch_first=True,
#      need_weights=False (in-proj, SDPA, out-proj).  MHA's forward carries python branches
#      on `need_weights`/fastpath that are graph breaks under torch.compile(fullgraph=True),
#      and this repo's performance story is no-recompile static shapes.  See tests.
#   2. Losses are returned UNWEIGHTED.  The reference multiplies commitment_loss by
#      commitment_weight inside the module.  This repo's `pgptlformer.LossBundle` carries
#      `aux={name: (tensor, weight)}` and `total()` takes no arguments precisely so a weight
#      lives next to its term; pre-multiplying here would either double-apply the weight or
#      hide it from `LossBundle.scalars()`.  `SRVQOutput.loss_terms` is already in the
#      `{name: (tensor, weight)}` shape and splices straight into `LossBundle.aux`.
#   3. The presence prefix is quantized to ROUND boundaries by default
#      (`prefix_depth_granularity: "round"`).  The reference truncates at any code POSITION.
#      Reason, and it is structural rather than cosmetic: slots within a round are
#      independent and computed jointly, so a mid-round cut declares some slots absent that
#      were produced by the same op as the slots kept.  Round boundaries are exactly the
#      cuts at which the round-causal dependency graph stays self-consistent -- round r' < r
#      never consumed anything from round >= r, so dropping rounds >= r leaves a computation
#      that is bit-identical to the one a shallower model would have run.  The reference
#      channels have code_count = 8 (slots=4, rounds=2), where a mid-round cut is a small
#      perturbation; here slots=32, so a mid-round cut would routinely mean half a round.
#      `prefix_depth_granularity: "position"` restores the reference behaviour exactly, and
#      is tested.
#   4. The support encoder is BIDIRECTIONAL by default (`encoder_causal: false`).  The
#      reference `CausalSupportEncoder` is strict-causal because its source is a streamed
#      time series.  A raster is not streamed: the codec is not autoregressive over support
#      columns, and left-to-right causality would forbid a column from seeing the glyph it
#      is part of.  `encoder_causal: true` restores the reference behaviour and is tested.
#      NOTE this does not touch round-causality, which is over CODES and is preserved.
#   5. The reconstruction decoder gains self-attention among target queries and a
#      configurable depth (`decoder_layers`).  The reference decoder is a single
#      cross-attention + FF over independent coordinate queries.  Reference-equivalence is
#      NOT claimed for the decoder; it is a measurement instrument for the codec, and 128
#      column queries that cannot see each other cannot express that adjacent columns of a
#      glyph agree.  The quantizer -- the thing this port is about -- is unchanged by it.
#   6. Repo idioms: `pgptlformer.getnorm` for every norm (so `norm` is a config key drawn
#      from the same NORM_KINDS table as the trunk), `pgptlformer.swiglu` for the FF
#      activation with the same fused single-matmul up/gate projection the trunk uses,
#      and `config_utils` value-reads throughout.
#
# ============================================================================================
# THE CODE LAYOUT, AND THE MEASUREMENT THAT CHOSE IT
# ============================================================================================
# The raster is 128x30, 1 bit per pixel.  A tiling has to be chosen for the support tokens
# (encoder input) and the reconstruction targets.  The corpus is ~1/4 a synthesized `tall`
# typeface and ~3/4 Computer Modern (cmr/cmss/cmtt), and a tiling fitted to either family's
# glyph geometry is the failure this corpus exists to expose.
#
# Measured on pairs_200k_v2.npz by `tools/measure_srvq_layout.py`, which is shipped so this
# claim is falsifiable by rerunning it rather than by trusting the comment. All 200k rows for
# the corpus-level figures, 3000 rasters/family for the component statistics:
#
#   connected components (4-connected), median bbox h x w and aspect h/w:
#       cmr   3x2  aspect med 1.00  p90 2.00  max  8.0   53.1 components/page
#       cmss  3x2  aspect med 1.00  p90 2.00  max  7.0   46.0
#       cmtt  2x2  aspect med 1.00  p90 2.00  max  6.0   49.6
#       tall 15x2  aspect med 5.00  p90 13.50 max 30.0   25.4
#   ink_fraction: cmr .071  cmss .072  cmtt .065  tall .197
#   n_ink_rows:   cmr 13.7  cmss 12.7  cmtt 12.9  tall 28.9  (tall: 89.9% of pages clipped)
#
# A per-tile ENTROPY comparison is confounded -- tall pages carry ~3x the ink under any
# tiling, which is a corpus fact and not a tiling defect.  The unconfounded, purely
# geometric test is how badly a tiling SHREDS a family's glyphs: mean number of tiles a
# connected component touches, tall vs the cmr/cmss/cmtt mean (1.00 = neutral):
#
#     tile hxw   ntok  tiles_per_cc cm / tall   ratio
#      30x8        16     1.19 / 1.19           1.01     <- full height
#      30x4        32     1.38 / 1.39           1.01     <- full height
#      30x2        64     1.76 / 1.78           1.01     <- full height
#      30x1       128     2.52 / 2.56           1.02     <- full height
#      15x16       16     1.17 / 1.68           1.44     <- the neutral band ENDS here
#      15x8        32     1.27 / 1.86           1.46
#      15x4        64     1.49 / 2.21           1.49
#      10x8        48     1.35 / 2.37           1.75
#       6x8        80     1.48 / 3.41           2.31     <- the nearest thing to "8x8"
#       5x16       48     1.42 / 3.53           2.49
#       2x16      120     1.97 / 7.73           3.93
#       2x4       480     2.59 / 10.49          4.05
#       1x4       960     3.86 / 20.08          5.20
#
# (8x8 itself is not a candidate: 8 does not divide 30. 6x8 is the nearest square-ish tile
# and it is the one a reader would otherwise have reached for.)
#
# The result is unambiguous and it is not a close call: ONLY tiles that span the full page
# height are family-neutral, and every tiling that cuts along y shreds the tall family
# 1.5x-5.2x more than Computer Modern.  The mechanism is exactly the geometry the corpus was
# built around -- tall glyphs are 14px median (22 p90, 30 max) high and 2px wide, so any
# horizontal cut line crosses them; both families have median glyph WIDTH 2 and p90 width
# 5-6, so once you stop cutting along y the two families are statistically the same object.
# A square 8x8 tile -- the thing one would reach for by habit -- lands at ratio 2.3 and is
# precisely the assumption this data exists to break.
#
# So: TILE = 30 x 1, i.e. one full-height column per token.
#     support/target = 128 tokens of 30 features.
# Among the three neutral candidates (30x4 1.01, 30x2 1.01, 30x1 1.02 -- a three-way tie
# within noise on the primary criterion) the tie is broken on decoder resolution: 30x1 asks
# one query vector for 30 bits, 30x4 asks for 120.  Finest neutral tiling wins.
# The choice is a config key (`tile_height`/`tile_width`), not a constant, so the claim
# above is falsifiable without editing this file.
#
# CODE BUDGET.  slots=32, rounds=10 -> code_count = 320, codebook_size = 512.
#   * The decoder stream length IS code_count.  The MTP head anchors A positions
#     (num_anchors=160 in the shipped mtp configs), and needs a target stream meaningfully
#     longer than A: 320 = 2*160.  This, not rate, is what sets code_count.
#   * MEASURED CAVEAT, see "WHAT IT ACTUALLY DID" below: after a 20k-step fit only the
#     first ~4 rounds (128 codes) carry information, which is BELOW num_anchors=160. The
#     budget is stated here as designed; the fit says the design is not yet met.
#   * 320 codes x 9 bits = 2880 bits against a 3840-bit raster (75%), and against a measured
#     upper bound on the raster's entropy of <= 996 bits (cmr) / 1526 bits (tall) -- the
#     fully-sampled 2x4-tile marginal-entropy sum, which upper-bounds the joint.  The budget
#     is therefore ~2-3x the information actually present.  That is a deliberate consequence
#     of the MTP stream-length requirement and it is stated rather than tuned away; it is
#     also the reason codebook utilization is worth measuring rather than assuming.
#
# ============================================================================================
# CODEBOOK UTILIZATION IS A RESULT
# ============================================================================================
# BY DEFAULT there is NO anti-collapse machinery in this file, and the shipped configs run
# that way: `simvq` is "off" in both.  No EMA codebook updates, no dead-code restarts, no
# rotation trick, no entropy bonus, no k-means init.  Codebooks are plain nn.Parameters
# initialized normal(std=code_dimension**-0.5), exactly as the reference, and they are
# trained only by `codebook_loss`.  If the codebook collapses, this study is where that is
# demonstrated, so the telemetry below is first-class and always on:
#
#     srvq/util_frac_round[r]     fraction of the codebook used, per round (EMA-window)
#     srvq/util_frac_slot[r,s]    ... per (round, slot)
#     srvq/perplexity_slot[r,s]   exp(H) of the EMA code distribution, in [1, codebook_size]
#     srvq/dead_codes_slot[r,s]   codes whose EMA usage is below `dead_code_threshold`
#     srvq/batch_perplexity_slot  same, from THIS batch only (no window)
#     srvq/recon_bit_error        mean bit error rate of the reconstruction
#     srvq/recon_ink_recall       recall on inked pixels (bit error is dominated by the ~90%
#                                 background, so a codec that emits all-zero scores 0.07)
#
# WHAT IT ACTUALLY DID.  20,000 steps at batch 256 (5.1M pages, ~26 epochs) on the shipped
# block, measured on the recorded val split (3,840 pages) by `tools/fit_srvq.py`.  These are
# the numbers, not a summary of them:
#
#   reconstruction at full depth (320 codes), val split.  bit error is reported against the
#   ALL-BLANK baseline, because ink is 6.5%-19.7% of pixels and a blank page already scores
#   ~0.90 bit accuracy for free; ink F1 is the number with content.
#
#     family   ink     bit error   blank    rel. gain   ink P    ink R    ink F1
#     cmr      0.0716    0.0695    0.0716      2.9%     0.527    0.283    0.369
#     cmss     0.0728    0.0654    0.0728     10.2%     0.574    0.397    0.470
#     cmtt     0.0645    0.0636    0.0645      1.4%     0.515    0.240    0.327
#     tall     0.1981    0.1531    0.1981     22.7%     0.636    0.531    0.579
#     all      0.1024    0.0884    0.1024     13.7%     0.598    0.418    0.492
#
#   THE TALL QUARTER RECONSTRUCTS BETTER THAN THE COMPUTER MODERN QUARTERS, NOT WORSE, and
#   by a wide margin: F1 0.579 against 0.327-0.470, and a 22.7% bit-error gain over blank
#   against 1.4%-10.2%.  This inverts the expectation the corpus was built to test.  It is
#   consistent with the geometry rather than at odds with it: the tiling was chosen NOT to
#   privilege either family, and what is left is that tall's glyphs are large-featured
#   (15x2 median bbox, 28.9 inked rows/page) while Computer Modern's are 2x2 and 3x2 with
#   13 inked rows, so CM detail is the first thing a lossy codec drops.  cmtt is the worst
#   case at 1.4% over blank -- a monospace face at 5-9pt is very nearly the hardest thing
#   in the corpus, and at this fit it is close to unreconstructed.
#
#   codes used per (round,slot), of 512:   38.2 mean          dead codes: 92.5%
#   mean code perplexity:                  16.7
#   effective bits/page (sum log2 ppl):    794.5   against a nominal 320*9 = 2880
#
#   per round, mean codes used / mean perplexity:
#     r0  87.0 / 43.6    r1  91.1 / 52.3    r2  61.3 / 25.9    r3  68.2 / 32.9
#     r4  10.6 /  1.19   r5  47.8 /  5.76   r6   2.5 /  1.39   r7   7.8 /  1.64
#     r8   4.6 /  1.62   r9   1.1 /  1.03
#
# ROUNDS 4-9 ARE ESSENTIALLY DEAD.  Round 9 uses 1.06 codes at perplexity 1.03 -- it emits a
# constant.  The depth curve says the same thing from the reconstruction side: ink F1 by
# prefix depth is 0.183, 0.307, 0.364, 0.462, 0.469, 0.480, 0.485, 0.486, 0.491, 0.492, so
# 94% of the achieved quality is in the first four rounds (128 codes) and rounds 5-10 add
# +0.030 between them.  THE EFFECTIVE CODE BUDGET IS ~128, NOT 320.  That matters for the
# study rather than only for the codec: it is below the shipped mtp num_anchors of 160.
#
# This is not a porting bug and it is not an initialization artifact.  The obvious mechanism
# -- `code_query` is RMSNormed so ||q|| = sqrt(64) = 8 exactly while the codebook inits at
# std = D**-0.5 so ||t|| ~= 1, an 8x radial mismatch that the codebook_loss has to close
# before any of it is used, and unselected entries never receive gradient -- was TESTED and
# REFUTED.  Sweeping the init std with everything else fixed (4,000 steps, batch 128):
#
#     init std   ||t||   ink F1    perplexity   codes used   effective bits
#     0.125 (=D^-0.5, the reference)  1.00   0.467     12.6         29.6          697
#     1.000 (matches ||q||)           8.00   0.466      4.6         18.8          242
#     2.000                          16.00   0.373      1.5          4.6          127
#
# Matching the norms makes utilization strictly WORSE, monotonically.  The reference's
# std = code_dimension**-0.5 is the best of the three and is kept unchanged; no config key
# was added for something the measurement says not to turn.
#
# ============================================================================================
# SIX ARMS: SIMVQ, AND WHAT THEY DID TO THE METRIC THE STUDY WAS BLOCKED ON
# ============================================================================================
# The `simvq` key above was added to test arXiv:2411.02038 against the collapse recorded in
# this header.  Six 20,000-step fits at batch 256, one protocol, `tools/fit_srvq.py`, val
# split 4,000 pages, GPU, bf16 autocast.  A-C are the A/B; D-F are CONTROLS chosen before
# the arms were read.
#
#   READ THIS FIRST: every number below is at ink_pos_weight = 4.0, the shipped value.  The
#   "WHAT IT ACTUALLY DID" block above was measured at 1.0, before the ln(w) threshold
#   commit.  A_baseline_off, not that block, is the baseline these six share.
#
#   arm                        used     ppl   dead%    bits   pos>=1b   biterr   ink F1
#   A  baseline, seed 0        23.5   12.37   95.41   561.3      136    0.0792   0.5757
#   B  simvq=per_position      71.3   35.05   86.07   587.3      107    0.0801   0.5596
#   C  simvq=shared           115.7   42.98   77.39   727.9      128    0.0766   0.5909
#   D  baseline, seed 1        30.5   12.78   94.04   592.7      153    0.0804   0.5681
#   E  baseline, lr 1e-3       15.0   10.82   97.06   391.2       85    0.0545   0.7270
#   F  baseline, init x0.8175  25.1   11.53   95.09   559.1      136    0.0812   0.5583
#
#   `used`/`ppl` are means over the 320 (round, slot) codebooks of 512.  `bits` is
#   sum log2(perplexity) over code positions.  `pos>=1b` counts code positions whose own
#   code distribution carries at least one bit, i.e. perplexity >= 2 -- the operationalized
#   "effective code budget", the thing that has to clear mtp num_anchors = 160.
#
#   per-round mean perplexity, which is where the story is:
#     A   69.3  27.6   4.4  15.5   1.2   1.1   1.4   1.1   1.0   1.0
#     B  281.0  44.0   1.9  17.4   1.0   1.0   1.1   1.0   1.0   1.0
#     C  250.5  90.1  79.4   3.6   1.1   1.0   1.0   1.0   1.0   1.0
#     D   68.5  27.4  19.8   2.8   3.0   1.6   1.3   1.1   1.1   1.2
#     E   54.2  30.3  16.3   1.0   1.0   1.0   1.0   1.3   1.0   1.0
#     F   57.5  26.8  20.9   2.7   2.0   1.1   1.1   1.0   1.0   1.0
#
# 1. THE MECHANISM REPRODUCES.  SimVQ does what the paper says, and it is not a no-op.  The
#    transform trains hard: relative Frobenius change of W is 2.61 (per_position) and 3.57
#    (shared), its largest singular value moves 1.20 -> 13.07 and 1.15 -> 8.35, its condition
#    number 855 -> 17,967 and 133 -> 83,356, and its gradient is non-zero throughout
#    (1.7e-2 first step, 3.5e-4 last).  Codebook occupancy rises exactly as advertised:
#    round 0 goes from 86.5 codes of 512 at perplexity 69 to 422.7 at 281 (B) and 399.4 at
#    250 (C).  The controls say this is the reparameterization and not a confound: matching
#    SimVQ's init scale WITHOUT its transform (F, codebook x0.8175 so ||t|| matches SimVQ's
#    0.814) reproduces none of it -- 25.1 codes used against A's 23.5 -- and raising the
#    learning rate 3.3x (E) moves utilization the WRONG way, to 15.0.  Nothing but the
#    transform produces the transform's effect.
#
# 2. AND IT DOES NOT UNBLOCK THE STUDY.  No arm clears 160 effective positions; the two
#    SimVQ arms are the two LOWEST of the four at lr 3e-4 (107 and 128 against 136/153/136).
#    What SimVQ bought is bits per position, not positions: C carries 727.9 effective bits
#    against a baseline family mean of 571.0 (+27%, 8.3 sd) while its position count falls.
#    Its reconstruction gain is NOT established -- ink F1 0.5909 against a baseline-family
#    {0.5757, 0.5681, 0.5583}, mean 0.5674, sd 0.0087.  That is +2.70 sd but INSIDE a 95%
#    prediction interval from n=3 (half-width 0.043), and the gain (+0.0152 over A) is
#    smaller than the baseline family's own range (0.0174).  Do not report C as a win.
#
# 3. THE BLOCKING METRIC CANNOT ADJUDICATE ITSELF.  `pos>=1b` moved 136 -> 153 on a SEED
#    CHANGE ALONE (A vs D, everything else identical).  That is 17 points of noise against
#    the 24-point gap (136 -> 160) it was introduced to settle, at n=2 seeds.  "Nothing
#    clears 160" IS THEREFORE NOT DEFENSIBLE FOR THE BASELINE from this data -- the honest
#    statement is that the baseline is 136-153 and 160 has not been excluded.  To exclude
#    it, from a range-based sd of ~15 on n=2 (itself very uncertain: the 95% interval on an
#    sd estimated from two points spans roughly half to several times the estimate), a
#    one-sided test at 80% power needs about 8 seeds per arm -- ~3 GPU-hours at this
#    protocol -- and the sd should be re-estimated after the first four rather than trusted
#    from two.
#      WHY it is this noisy is structural, and it will not go away with a better threshold:
#      slots within a round are computed jointly and live or die together, so the statistic
#      moves in blocks of up to `slots` = 32, and the marginal round sits exactly on the
#      cut (rounds 3-4 are 15.5/1.2 in A, 2.8/3.0 in D, 2.7/2.0 in F).  Its effective sample
#      size is `rounds` = 10, not `positions` = 320.  A count with a 32-position quantum
#      cannot resolve a 24-position question at any n.
#      USE `bits` INSTEAD for codec health: on the same three baseline arms it is
#      571.0 +- 18.8 (CV 3.3%) and it separates C at +8.3 sd, where the position count puts
#      C at -1.4 sd.  It is smooth, threshold-free and sums over all 320 positions.  It does
#      not answer the MTP question, which is about positions -- see 5.
#
# 4. WHICH ROUNDS CARRY INFORMATION IS NOT STABLE, and an earlier reading of this file
#    overstated it.  Rounds 2 and 3 SWAP between seeds: 4.4/15.5 in A, 19.8/2.8 in D,
#    20.9/2.7 in F.  "Rounds 4-9 are dead" is also too strong -- D has round 4 at 3.0 and
#    round 5 at 1.6, F has round 4 at 2.0.  The strongest claims the six arms actually
#    support, stated as the min and max over all six:
#      * rounds 0 and 1 are alive in 6/6 arms, never below perplexity 26.8.
#      * rounds 6, 7, 8, 9 are degenerate in 6/6 arms, never above 1.43 -- 128 positions
#        that no intervention tried here (either SimVQ variant, a 3.3x learning rate, an
#        init rescale, a seed) moved off a near-constant.
#      * the number of rounds at perplexity >= 4 is 3 or 4 in 6/6 arms.
#    So 3-4 rounds carry essentially everything, which at slots = 32 is 96-128 positions,
#    and WHICH of rounds 2-5 is marginal is a coin flip.  This is a claim about rounds at
#    slots = 32.  It does NOT establish that the alive-round count is invariant to the
#    slots/rounds split, and nothing here has tested that.
#
# 5. THE LEARNING RATE DWARFS ALL OF IT, and it was found in a control.  E, which changes
#    only lr 3e-4 -> 1e-3, reconstructs far better than every other arm: ink F1 0.7270
#    against 0.5583-0.5909, bit error 0.0545 against 0.0766-0.0812, and per family
#    cmr 0.601 / cmss 0.674 / cmtt 0.598 / tall 0.826 against 0.436-0.449 / 0.552-0.560 /
#    0.353-0.388 / 0.647-0.699.  cmtt -- the family this header calls "close to
#    unreconstructed" -- goes 0.379 -> 0.598.  That is +0.16 ink F1 against SimVQ's
#    unestablished +0.015, and it says the 3e-4 in tools/fit_srvq.py is simply too low and
#    every reconstruction number measured at it, including the ones above, is off the pace.
#      E ALSO HAS THE WORST UTILIZATION OF ANY ARM (15.0 codes used, 391.2 bits, 85
#      positions).  So utilization and reconstruction come apart, and the direction depends
#      on what is varied: among the five arms at lr 3e-4 the two track each other
#      (r(bits, ink F1) = +0.82), but adding E flips the correlation negative (-0.71).
#      Utilization is a within-protocol proxy for codec health at best.  It is NOT a
#      quantity to optimize across a protocol change, and this file should stop treating a
#      collapsed codebook as self-evidently the problem to solve.
#
# THE REMEDY IS NOT CHOSEN HERE, AND THIS FILE DOES NOT CHOOSE IT.  An effective budget of
# ~128 codes against num_anchors=160 has three ways out, and which one the study takes is
# the owner's call, not the wiring's.  All three are reachable BY CONFIG ALONE, with no
# code change:
#
#   1. lower the head's anchor count.   `model_config.mtp.num_anchors`.  Validated against
#      the stream length at construction: srvq_schema rejects num_anchors >= code_count and
#      num_anchors + depth > code_count, loudly, once, before anything is built.
#   2. reallocate rounds into slots.    `slots` x `rounds` at a fixed product keeps
#      code_count and moves capacity out of the rounds that died and into a round that
#      does not (32x10 -> 64x5, say).  `prefix_depth_probabilities` must then have
#      `rounds` entries, which the schema also checks; nothing else in the file is tied to
#      the split.
#   3. turn on anti-collapse machinery.  `simvq` = "per_position" or "shared", the SimVQ
#      reparameterization (see the SIMVQ block on SupportConditionedRVQ).  It is the
#      mechanism aimed at the diagnosis this file records -- codebook_loss's gradient
#      reaches the argmax winner's row and no other, so an unselected entry never moves --
#      because a step on the linear map moves every entry at once.  "off", the shipped
#      value in both configs, is bit-identical to the codec without it, which is why the
#      paragraph above says "by default".
#      MEASURED, AND IT DOES NOT DELIVER THIS REMEDY.  See the six-arm block: the mechanism
#      reproduces (occupancy up 3-5x, controls rule out init scale and learning rate) but
#      the effective position count goes DOWN, 136 -> 107 (per_position) / 128 (shared),
#      and the reconstruction gain is inside the baseline's own seed spread.  It buys bits
#      per position, which is not what num_anchors needs.  Left reachable and OFF; it is a
#      recorded negative result, not a lever to reach for.
#
# WHAT THE SIX ARMS SAY THE DECISION SHOULD NOW REST ON.  Not on remedy 3, and not on the
# position count as currently measured:
#   * The gate itself is unsound at n=1.  Before any of these three is chosen on the basis
#     of "the budget is ~128", the baseline needs k seeds -- ~8 to exclude 160 at 80% power,
#     with the sd re-estimated after four.  One fit cannot decide it and this file should
#     not pretend otherwise.
#   * Remedy 2 is the one this data actually motivates, and for a reason the header did not
#     previously have: the alive-round count is 3-4 in 6/6 arms and rounds 6-9 are
#     degenerate in 6/6, across both SimVQ variants, a 3.3x learning rate and two seeds.
#     Depth past ~4 rounds is not being used by anything.  If the alive-round count is a
#     property of round-causal DEPTH rather than of slot width, then 64x5 puts 3 alive
#     rounds at 192 positions and clears 160 with margin.  THAT CONDITIONAL IS UNTESTED --
#     it is the one arm worth running next, and what it would settle is precisely whether
#     alive-round count is invariant to the slots/rounds split.  If it is not, remedy 1 is
#     the honest fallback.
#   * Fix the learning rate first, whatever is chosen.  E reconstructs +0.16 ink F1 over
#     every other arm by changing lr alone, so every arm above is a comparison between
#     under-trained codecs, and a shape decision taken at 3e-4 may not survive at 1e-3.
#
# The usage EMA is a `persistent=False` buffer updated under no_grad.  It is READ-ONLY with
# respect to the model: nothing in the forward path branches on it and no parameter is
# written from it.  That is the whole point -- it is an instrument, not a controller.
#
# ============================================================================================
# HOT PATH RULES (this repo's, and they are enforced by tests)
# ============================================================================================
#   * Every shape is static.  The round loop is a python `for` over a construction-time int,
#     so it unrolls at trace time; there is no data-dependent shape anywhere.
#   * No `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`, and no python branch
#     on a tensor value in any forward path.  Every check that could be a hot-path assert
#     lives in `__init__` (shapes, config coherence) or in `validate_raster_batch`, which is
#     a DATASET-PREP entry point called once, off the training path.
#   * Telemetry returns device tensors.  Nothing is formatted, nothing is synced; the caller
#     hands them to loader.DeferredScalarLog like every other scalar in this repo.
#
# ============================================================================================
# INTEGRATION -- where each seam landed, and the one thing that is subtle
# ============================================================================================
# WIRED.  This section was written before the wiring and is kept as the contract; each seam
# now names the code that satisfies it, and the two places where the plan was wrong are
# marked CORRECTION rather than quietly rewritten.
#
# 0. THE SUBTLE ONE, first, because it changes what a "target" is.
#    Under the analytic tokenizer the decoder targets were a COLUMN OF THE NPZ.  Under SRVQ
#    they are a FUNCTION OF THE MODEL'S OWN PARAMETERS, recomputed every step: the codec
#    encodes the raster and argmaxes, and those ids become `targets` / `decoder_input_ids`.
#    Three consequences the wiring must not paper over:
#      * `targets` are int64 ids from an argmax, so NO gradient flows from the main CE back
#        into the codec through them.  The codec is trained ONLY by its own three terms
#        (`srvq_recon`, `srvq_codebook`, `srvq_commit`).  That is what joint end-to-end
#        means here, and it is not the same as "the CE trains the tokenizer".
#      * the label set therefore DRIFTS while the trunk learns to predict it.  Main CE is
#        comparable between the two arms of this study (both drift identically at a fixed
#        seed) but is NOT comparable to any analytic-tokenizer run.
#      * the codec forward must run under the same autocast region as the trunk, and its
#        parameters must be in the optimizer.
#    WIRED: `SRVQCodec.build_decoder_stream` builds the row (rolled-in pad, codes, eos,
#    trailing pad -- the layout mtp_head's masks assume), `pgptlformer.forward_t5` calls it
#    before anything reads `decoder_input_ids`, and the codec is a SUBMODULE of
#    PGPT_Lformer, so it is inside the same autocast region and the same compiled graph and
#    its parameters are in model.parameters() by construction.  The gradient claim is a
#    test, not a comment: tests/test_srvq.py::
#    test_no_gradient_reaches_the_codec_from_the_main_cross_entropy.
#
#    CORRECTION, not anticipated here: with the presence-prefix curriculum on, the target
#    row must be TRUNCATED to the drawn depth.  Rounds past the draw were computed but
#    declared absent -- the reconstruction decoder never consumed them and neither loss saw
#    them -- so their argmax ids are not the ids a full-depth encode would produce, and
#    training the trunk on them is training it on noise.  `build_decoder_stream` takes
#    `active_codes` for exactly this and puts the eos at the end of the drawn prefix.
#
# 1. loader.py -- Hyperparameters.model_config gains `"srvq": None`, so that
#    tests/test_config_schema.py's schema/dataclass equality still holds once
#    srvq_schema.SRVQ_MODEL_KEY is installed (see srvq_schema.py's header for that half).
#    WIRED, and the configs moved up into configs/ in the same commit.
#
# 2. loader.py -- the paired batch has to carry the RASTER, not just the token row.
#    `paired_loader.PairedT5DataLoader.next_batch()` returns `(enc [B,enc_len], img [B,T])`.
#    `srvq.unpack_image_tokens(img)` -> `[B,30,128]` float bits is static-shape and
#    sync-free, so it can be called on the batch as-is; `srvq.validate_raster_batch(...)` is
#    the ONE-TIME check and belongs beside
#    `paired_loader.validate_decoder_pad_convention`, at loader construction.
#    CORRECTION: it is not "beside" it, it REPLACES it.  The paired loader pads its rows to
#    T and validates the pad convention of a decoder row it produces; in srvq mode it
#    produces no decoder row at all (the 481-token analytic row does not fit the 384-wide
#    decoder rows an srvq config declares, and must not be made to).  So
#    `raster_mode=True` hands the raster over unpadded, checks the raster convention here,
#    and the decoder-row convention is checked once in loader.main against the row
#    build_decoder_stream actually builds, at both extremes of the curriculum.
#
# 3. pgptlformer.py -- `forward_t5` builds `aux` (see LossBundle) as:
#        aux = {}
#        if z_loss is not None:   aux["z"]   = (z_loss, self.z_loss_coefficient)
#        if mtp_loss is not None: aux["mtp"] = (mtp_loss, self.mtp_head.alpha)
#    SRVQ adds three entries, already in that exact shape and ALREADY CARRYING THEIR OWN
#    WEIGHTS, so the merge is one line and cannot drop or double-apply a weight:
#        aux.update(srvq_out.loss_terms)
#    The names are `srvq_recon`, `srvq_codebook`, `srvq_commit`.  `main` stays the pure
#    decoder CE over code ids -- nothing here is ever folded into it.
#    WIRED, as exactly that one line.
#
# 4. loader.py -- logging.  `LossBundle.scalars()` will now emit `srvq_recon_loss`,
#    `srvq_recon_weighted`, `srvq_codebook_loss`, ... automatically, so LOG_KEYS just needs
#    the names appended.  The utilization telemetry is separate and is NOT part of the
#    bundle: `SRVQOutput.telemetry` is a dict of detached device tensors keyed `srvq/...`;
#    the scalar-valued ones (`srvq/util_frac`, `srvq/perplexity`, `srvq/dead_codes`,
#    `srvq/batch_perplexity`, `srvq/recon_bit_error`, `srvq/recon_ink_recall`,
#    `srvq/recon_ink_precision`, `srvq/active_code_frac`) go straight into
#    DeferredScalarLog; the per-round and per-slot tensors (`srvq/util_frac_slot`,
#    `srvq/perplexity_slot`, `srvq/dead_codes_slot`, `srvq/batch_perplexity_slot`,
#    `srvq/util_frac_round`) are [rounds, slots] / [rounds] and want the array logger.
#    WIRED.  The split is `SRVQCodec.TELEMETRY_SCALAR_KEYS` / `TELEMETRY_ARRAY_KEYS`, so
#    the trainer routes by name and never inspects a shape per step, and a test asserts the
#    two tuples partition an actual forward's telemetry with the declared ranks.  There was
#    no array logger: `loader.DeferredArrayLog` is one, on the same deferred-pinned-copy
#    discipline as DeferredScalarLog, writing logs/<run>/srvq_telemetry.npz every
#    `srvq_array_log_every` steps (0 = off).  The telemetry crosses the forward boundary in
#    a new `LossBundle.telemetry` field -- the alternative was widening the forward's
#    return arity or stashing tensors on a module across a torch.compile boundary.
#
# The presence-prefix draw is the trainer's call, once per step, outside the compiled
# region: `active = codec.sample_active_codes(batch, device=device)`, passed as
# `active_codes=`.  Omitting it means "every code present", which disables the curriculum.
#    WIRED as the top-level hyperparameter `srvq_prefix_curriculum` (default true).  The
#    handle the trainer draws from is taken BEFORE torch.compile so the multinomial runs
#    eagerly; validation always encodes at full depth, so the val number does not move with
#    a random depth.

from __future__ import annotations

import dataclasses
import math
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_utils import ConfigError, cfg_choice, cfg_flag, cfg_get
from pgptlformer import NORM_KINDS, getnorm, swiglu

__all__ = [
    "SELECTION_KINDS", "PREFIX_GRANULARITY_KINDS", "SIMVQ_KINDS",
    "QuantizedCodes", "SRVQOutput", "SupportConditionedRVQ", "SRVQCodec",
    "unpack_image_tokens", "pack_bits_to_image_tokens", "validate_raster_batch",
    "IMG_TOKEN_OFFSET", "PAGE_H", "PAGE_W", "ROW_BYTES",
]


# the analytic bit-packing this codec REPLACES, retained only to read the npz.  see
# sample_image_t5.py: 16 bytes/row * 30 rows = 480 tokens, each a raw byte value + 256.
PAGE_H, PAGE_W, ROW_BYTES = 30, 128, 16
IMG_TOKEN_OFFSET = 256

SELECTION_KINDS = ("nearest", "categorical")
PREFIX_GRANULARITY_KINDS = ("round", "position")
# SimVQ (arXiv:2411.02038).  "off" is the default and is bit-identical to the pre-SimVQ
# codec.  See `SupportConditionedRVQ`'s SIMVQ section for what the two live values mean.
SIMVQ_KINDS = ("off", "per_position", "shared")


# ============================================================================================
# raster <-> npz token rows.  DATASET-PREP / LOADER SIDE, not the hot path.
# ============================================================================================

def unpack_image_tokens(img_tokens: torch.Tensor) -> torch.Tensor:
    """[B, >=480] int image-token rows -> [B, 30, 128] float bits, 1.0 = ink.

    Static shape, no host sync, no branch on a tensor value: pure shift-and-mask, so it is
    safe to call inside a compiled step if the loader hands raw token rows through.  The
    trailing EOS column of img_tokens (index 480) is dropped by the slice.

    It does NOT validate the token range -- that is `validate_raster_batch`'s job, once, at
    loader construction.  A row outside [256, 511] would silently alias here."""
    b = img_tokens[:, : PAGE_H * ROW_BYTES].to(torch.int64) - IMG_TOKEN_OFFSET
    b = b.reshape(-1, PAGE_H, ROW_BYTES, 1)
    # bit 7 is the leftmost pixel, matching np.unpackbits' big-endian default.
    shifts = torch.arange(7, -1, -1, device=img_tokens.device, dtype=torch.int64)
    bits = (b >> shifts) & 1
    return bits.reshape(-1, PAGE_H, PAGE_W).to(torch.float32)


def pack_bits_to_image_tokens(bits: torch.Tensor) -> torch.Tensor:
    """[B, 30, 128] bits (any dtype; nonzero = ink) -> [B, 480] int64 token rows.

    The inverse of `unpack_image_tokens` minus the EOS column.  Used by the reconstruction
    path so a decoded raster can be handed to the same renderer sample_image_t5.py uses."""
    b = (bits > 0).to(torch.int64).reshape(-1, PAGE_H, ROW_BYTES, 8)
    shifts = torch.arange(7, -1, -1, device=bits.device, dtype=torch.int64)
    packed = (b << shifts).sum(dim=-1)
    return (packed + IMG_TOKEN_OFFSET).reshape(-1, PAGE_H * ROW_BYTES)


def validate_raster_batch(img_tokens, sample_rows: Optional[int] = 4096) -> bool:
    """ONE-TIME dataset validation of the image-token convention.  Loader construction only.

    Same arrangement, and the same reason, as
    paired_loader.validate_decoder_pad_convention: this is a property of the DATASET, so it
    is checked once on a sample of rows rather than inside forward() on every step forever,
    where the `.any()` would be a host-device sync costing more than the bug it guards."""
    t = torch.as_tensor(img_tokens)
    if t.dim() != 2:
        raise ValueError(f"img_tokens must be [N, T], got shape {tuple(t.shape)}")
    if t.size(1) < PAGE_H * ROW_BYTES:
        raise ValueError(
            f"img_tokens rows are {t.size(1)} long; the raster needs "
            f"{PAGE_H * ROW_BYTES} = {ROW_BYTES} bytes/row * {PAGE_H} rows")
    if sample_rows is not None and t.size(0) > sample_rows:
        t = t[:sample_rows]
    body = t[:, : PAGE_H * ROW_BYTES].to(torch.int64)
    lo, hi = int(body.min()), int(body.max())
    if lo < IMG_TOKEN_OFFSET or hi > IMG_TOKEN_OFFSET + 255:
        raise ValueError(
            f"image tokens must lie in [{IMG_TOKEN_OFFSET}, {IMG_TOKEN_OFFSET + 255}] "
            f"(a raw byte value offset by {IMG_TOKEN_OFFSET}); this data has [{lo}, {hi}]. "
            f"srvq.unpack_image_tokens would alias silently.")
    return True


# ============================================================================================
# dataclasses
# ============================================================================================

@dataclasses.dataclass(frozen=True)
class QuantizedCodes:
    """Dense device view accompanied by explicit code-position presence.

    Field-for-field the reference's QuantizedCodes, with `code_vectors` added (the selected
    table rows WITHOUT straight-through, which is what the codes-only decode path needs)."""
    codes: torch.Tensor                     # [B, rounds, slots] int64
    present: torch.Tensor                   # [B, rounds, slots] bool
    logits: torch.Tensor                    # [B, rounds, slots, codebook_size]
    queries: torch.Tensor                   # [B, rounds, slots, code_dimension]
    selected_vectors: torch.Tensor          # [B, rounds, slots, code_dimension]
    straight_through_vectors: torch.Tensor  # [B, rounds, slots, code_dimension]
    codebook_loss: torch.Tensor             # scalar, UNWEIGHTED
    commitment_loss: torch.Tensor           # scalar, UNWEIGHTED


@dataclasses.dataclass(frozen=True)
class SRVQOutput:
    """Everything one codec step produced, with the loss terms already in LossBundle shape.

    `loss_terms` is `{name: (tensor, weight)}` and is spliced directly into
    `pgptlformer.LossBundle.aux`.  It is NOT a total; nothing here is pre-weighted, and
    there is deliberately no field called `loss`.  See LossBundle's docstring for the
    incident that arrangement exists to prevent."""
    quantized: QuantizedCodes
    code_tokens: torch.Tensor                        # [B, code_count] int64 vocab ids
    code_present: torch.Tensor                       # [B, code_count] bool
    reconstruction_logits: torch.Tensor              # [B, page_h, page_w] bit logits
    loss_terms: Mapping[str, Tuple[torch.Tensor, float]]
    telemetry: Mapping[str, torch.Tensor]            # detached device tensors


# ============================================================================================
# building blocks
# ============================================================================================

class _SwiGLUFeedForward(nn.Module):
    """The trunk's FF, verbatim in structure: ONE fused up/gate matmul, then swiglu, then
    the down projection.  (pgptlformer.vit22_tformer builds exactly this pair around
    `dense_swiggy`; the reference SRVQ's `SwiGLU` module is the same computation written as
    two named projections.)"""

    def __init__(self, width: int, multiplier: int):
        super().__init__()
        hidden = width * multiplier
        self.fused_denseproj_in = nn.Linear(width, hidden * 2, bias=False)
        self.swiggy = swiglu()
        self.denseproj_out = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.denseproj_out(self.swiggy(self.fused_denseproj_in(x)))


class _Attention(nn.Module):
    """Multi-head attention as in-proj -> SDPA -> out-proj.

    Deviation 1 from the port notes: this is `nn.MultiheadAttention(bias=False,
    dropout=0.0, batch_first=True, need_weights=False)` written out, so that
    torch.compile(fullgraph=True) captures it without a graph break.

    `key_mask` is [B, S] bool with True = REAL KEY (i.e. the complement of torch's
    `key_padding_mask`), broadcast to SDPA's bool attn_mask convention where True means the
    element takes part.  Callers must guarantee no row is fully masked; SupportConditionedRVQ
    does, structurally -- see the note on `_prefix_presence`.

    The mask is handed to SDPA as [B, 1, 1, S] and BROADCAST, never expanded to
    [B, H, Q, S].  That is not a style preference: see lint_mask_traffic.py.  The decoder's
    cross-attention at B=256, H=8, Q=128, KV=320 would be 83,886,080 bools = 83.9 MB per
    layer per step materialized, against 81.9 KB broadcast -- 1024x -- and it would buy
    nothing, because the mask does not vary along either the head or the query axis."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ConfigError(f"srvq width ({width}) must be divisible by heads ({heads})")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.kv_proj = nn.Linear(width, width * 2, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, query, memory, key_mask=None):
        b, q_len, _ = query.shape
        q = self.q_proj(query).reshape(b, q_len, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory)
        k, v = kv.chunk(2, dim=-1)
        s_len = memory.size(1)
        k = k.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        # [B, 1, 1, S], broadcast by SDPA. never .expand()-ed -- see the docstring.
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, q_len, self.width)
        return self.out_proj(out)


class _SupportEncoder(nn.Module):
    """Support encoder over tile tokens.  Reference: `CausalSupportEncoder`.

    Deviation 4: bidirectional by default (`encoder_causal`).  When `encoder_causal` is
    true this is the reference's strict-causal encoder; the causal mask is a
    construction-time buffer, so the choice never reaches the graph as a branch."""

    def __init__(self, *, tokens, features, width, heads, layers, ff_mult, norm_kind,
                 causal):
        super().__init__()
        self.tokens, self.width, self.causal = tokens, width, causal
        self.input_projection = nn.Linear(features, width, bias=False)
        self.positions = nn.Parameter(torch.empty(tokens, width))
        self.attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.attn_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.ff = nn.ModuleList(_SwiGLUFeedForward(width, ff_mult) for _ in range(layers))
        self.ff_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.final_norm = getnorm(norm_kind, shape=width)
        nn.init.normal_(self.positions, std=width ** -0.5)
        # True = may attend.  Registered either way so the state_dict shape does not depend
        # on the flag; used only when self.causal, which is a construction-time python bool.
        self.register_buffer(
            "causal_mask",
            torch.ones(tokens, tokens, dtype=torch.bool).tril(),
            persistent=False)

    def forward(self, source, source_present):
        # source [B, tokens, features]; source_present [B, tokens] bool, True = real token.
        x = self.input_projection(source) + self.positions.unsqueeze(0)
        # [B, 1, 1, S] and broadcast in the (default) bidirectional case; the causal arm
        # has to be [B, 1, S, S] because the mask genuinely varies along the query axis,
        # but that is S*S = 128*128 per row, not H*Q*KV. see lint_mask_traffic.py.
        mask = source_present[:, None, None, :]
        if self.causal:
            mask = mask & self.causal_mask[None, None, :, :]
        for attn, an, ff, fn in zip(self.attn, self.attn_norms, self.ff, self.ff_norms):
            h = an(x)
            x = x + _masked_self_attn(attn, h, mask)
            x = x + ff(fn(x))
        return self.final_norm(x)


def _masked_self_attn(attn: _Attention, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """self-attention with an explicit [B, 1, S, S] boolean mask (True = may attend).

    Split out of `_Attention` because `_Attention.forward` takes a KEY mask, which cannot
    express the causal case; both share the same projections."""
    b, s, _ = h.shape
    q = attn.q_proj(h).reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    k, v = attn.kv_proj(h).chunk(2, dim=-1)
    k = k.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    v = v.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attn.out_proj(out.transpose(1, 2).reshape(b, s, attn.width))


def _prefix_presence(*, batch, positions, device, active_codes):
    """Explicit nested-prefix presence, [B, positions] bool.

    Reference: `_explicit_prefix_presence`.  `active_codes` is an integer [B] tensor of
    code-position counts; position i is present iff i < active_codes[b].

    INVARIANT relied on downstream: active_codes >= 1 for every row, so round 0 always has
    at least one present slot, so the prior-code attention at rounds >= 1 never sees a fully
    masked key row.  A fully masked softmax row is NaN -- this repo has already paid for
    that lesson once in the flex-prefill path.  `sample_active_codes` guarantees it by
    construction (it returns index+1, and with round granularity a multiple of `slots`),
    and __init__ rejects a prefix distribution that could produce 0."""
    if active_codes is None:
        return torch.ones((batch, positions), dtype=torch.bool, device=device)
    index = torch.arange(positions, device=device).unsqueeze(0)
    return index < active_codes.unsqueeze(1)


# ============================================================================================
# the quantizer
# ============================================================================================

class SupportConditionedRVQ(nn.Module):
    """Round-causal, support-conditioned vector quantizer.

    Port of the reference class of the same name; see the file header for the exact
    kept/changed list.  The serialized result is a terse sequence of categorical ids.  Round
    queries revisit the source support and prior codes; nothing subtracts a rounded vector
    from a latent."""

    # ---------------------------------------------------------------------------------------
    # SIMVQ -- "Addressing Representation Collapse in Vector Quantized Models with One Linear
    # Layer", arXiv:2411.02038 (ICCV 2025), reference impl github.com/youngsheen/SimVQ,
    # `taming/modules/vqvae/quantize.py::SimVQ`.  OFF BY DEFAULT: `simvq="off"` is
    # bit-identical to the codec before this existed, so the collapsed baseline in the file
    # header stays reachable and reproducible without a checkout.
    #
    # THE DIAGNOSIS, which is why this and not a norm fix.  `codebook_loss` is
    # ||selected - sg(q)||^2, and `selected` is a GATHER: its backward scatters gradient into
    # the argmax winner's row and nowhere else.  An entry that is never selected never moves,
    # forever.  That is "disjoint codebook optimization" verbatim, and it is consistent with
    # the refuted init-std sweep in the file header -- a scale intervention cannot fix a
    # SUPPORT problem.
    #
    # THE REPARAMETERIZATION, mapped term for term onto the reference:
    #     reference:  embedding.weight  [K, D], normal(std=D**-0.5), requires_grad=False
    #                 embedding_proj    nn.Linear(D, D), WITH bias, learned
    #                 quant_codebook = embedding_proj(embedding.weight)
    #     here:       self.codebooks    [R, S, K, D], normal(std=D**-0.5), requires_grad_(False)
    #                 code_transform_{weight,bias}, learned
    #                 _effective_table(r) = codebooks[r] @ W^T + b
    # `quant_codebook` is used by the reference for BOTH the distance argmin and the selected
    # vector z_q, and so is `_effective_table` here: it replaces `self.codebooks[r]` at the
    # ONE place the old code read it, so the score, the gather, the straight-through, the
    # codebook/commitment losses and `lookup` all see the transformed table and cannot
    # disagree about what a code IS.  The STE is untouched (`q + (selected - q).detach()`,
    # reference `z + (z_q - z).detach()`), and so are the two loss expressions.
    # `self.codebooks` stays an nn.Parameter with requires_grad False rather than becoming a
    # buffer -- exactly what the reference does -- so the state_dict keys are unchanged and a
    # baseline checkpoint loads into a SimVQ model and vice versa.
    #
    # Init is nn.Linear's own: both W and b uniform(-D**-0.5, +D**-0.5).  Not a choice, just
    # the reference's `nn.Linear(e_dim, e_dim)` written out because W is batched here.
    #
    # SHARED ACROSS POSITIONS, OR PER POSITION?  This codec has R*S = 320 codebooks, not one,
    # so the paper does not answer it and both are offered rather than asserted:
    #   "per_position"  W is [R, S, D, D]: one transform per codebook, which is the literal
    #                   translation of "one linear layer per codebook".  Each W still gets
    #                   gradient from every selection AT ITS OWN POSITION (batch B per step,
    #                   against the <= B distinct rows the gather touches), and moves all K
    #                   entries of its codebook.  This is the paper's claim tested where the
    #                   paper makes it -- WITHIN a codebook.
    #   "shared"        W is [1, D, D]: every codebook is a different frozen basis through one
    #                   common linear map, so a gradient from round 0 also moves round 9's
    #                   table.  That is an EXTRAPOLATION beyond the paper and is labelled as
    #                   one; it is here because rounds 4-9 are the dead ones and "does
    #                   borrowed gradient revive them" is the question the study is stuck on.
    # Cost at the shipped shape (R=10, S=32, D=64): per_position adds 1.31M params to a 30.6M
    # codec (+4.3%) and one [S,K,D]x[D,D] einsum per round (67 MMAC, batch-independent).
    # ---------------------------------------------------------------------------------------

    def __init__(self, *, width, heads, ff_mult, slots, rounds, codebook_size,
                 code_dimension, selection, norm_kind, simvq="off"):
        super().__init__()
        if selection not in SELECTION_KINDS:
            raise ConfigError(f"srvq selection must be one of {SELECTION_KINDS}, got {selection!r}")
        if simvq not in SIMVQ_KINDS:
            raise ConfigError(f"srvq simvq must be one of {SIMVQ_KINDS}, got {simvq!r}")
        self.width, self.heads = width, heads
        self.slots, self.rounds = slots, rounds
        self.codebook_size, self.code_dimension = codebook_size, code_dimension
        self.selection = selection
        self.code_count = slots * rounds

        self.slot_queries = nn.Parameter(torch.empty(slots, width))
        self.round_embeddings = nn.Parameter(torch.empty(rounds, width))
        self.codebooks = nn.Parameter(
            torch.empty(rounds, slots, codebook_size, code_dimension))
        if selection == "categorical":
            self.code_bias = nn.Parameter(torch.zeros(rounds, slots, codebook_size))
        else:
            self.register_parameter("code_bias", None)

        self.code_to_model = nn.Linear(code_dimension, width, bias=False)
        self.query_to_code = nn.Linear(width, code_dimension, bias=False)
        self.support_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        # round 0 has no prior codes; the reference builds `rounds` prior-attention modules
        # and leaves index 0 unused.  Building `rounds - 1` instead would renumber every
        # subsequent module and make a checkpoint from the reference unloadable, so the
        # unused slot is kept and never called.
        self.prior_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        self.attention_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forward_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forwards = nn.ModuleList(
            _SwiGLUFeedForward(width, ff_mult) for _ in range(rounds))
        self.query_norm = getnorm(norm_kind, shape=code_dimension)

        nn.init.normal_(self.slot_queries, std=width ** -0.5)
        nn.init.normal_(self.round_embeddings, std=width ** -0.5)
        nn.init.normal_(self.codebooks, std=code_dimension ** -0.5)

        # --- SimVQ.  See the SIMVQ block above for the reference mapping. -------------------
        self.simvq = simvq
        if simvq == "off":
            self.register_parameter("code_transform_weight", None)
            self.register_parameter("code_transform_bias", None)
        else:
            # THE CODEBOOK IS FROZEN, and stays an nn.Parameter (the reference sets
            # requires_grad=False on nn.Embedding's weight for the same reason): a buffer
            # would rename the state_dict key and stop a baseline checkpoint loading.
            self.codebooks.requires_grad_(False)
            groups = self.code_count if simvq == "per_position" else 1
            bound = code_dimension ** -0.5   # nn.Linear(D, D)'s default for weight AND bias
            # RNG-NEUTRAL INIT.  Drawn from a dedicated generator seeded off the run's own
            # seed, so turning SimVQ on does not shift the global RNG stream and every OTHER
            # parameter in the codec -- including the decoder's, constructed after this
            # module -- gets bit-identical init draws with the gate on and off.  That is
            # what makes the before/after fit an A/B on the mechanism rather than on an
            # init reshuffle; see requirement 4 of the measurement.
            seed = (torch.initial_seed() + 0x5119Ac) & ((1 << 63) - 1)
            g = torch.Generator().manual_seed(seed)
            w = torch.empty(groups, code_dimension, code_dimension).uniform_(
                -bound, bound, generator=g)
            b = torch.empty(groups, code_dimension).uniform_(-bound, bound, generator=g)
            self.code_transform_weight = nn.Parameter(w)
            self.code_transform_bias = nn.Parameter(b)

    def _effective_table(self, r: int) -> torch.Tensor:
        """the codebook of round `r`, [slots, codebook_size, code_dimension].

        Reference: `quant_codebook = self.embedding_proj(self.embedding.weight)`.  With
        `simvq="off"` this is the raw parameter and the returned tensor is the same object
        the pre-SimVQ code read, so the gate-off path is bit-identical rather than merely
        equivalent.  `r` is a python int from a construction-time range, so the branch on
        `self.simvq` (a construction-time string) never reaches the graph."""
        table = self.codebooks[r]                                    # [S, K, D]
        if self.simvq == "off":
            return table
        if self.simvq == "shared":
            return torch.einsum("skd,ed->ske", table, self.code_transform_weight[0]) \
                + self.code_transform_bias[0]
        begin = r * self.slots
        w = self.code_transform_weight[begin:begin + self.slots]     # [S, D, D]
        b = self.code_transform_bias[begin:begin + self.slots]       # [S, D]
        return torch.einsum("skd,sed->ske", table, w) + b.unsqueeze(1)

    def forward(self, support, *, source_present, active_codes=None, teacher_codes=None,
                sample=False, generator=None):
        """support [B, S, width]; source_present [B, S] bool.

        `active_codes` [B] int (nested prefix length in CODE POSITIONS), `teacher_codes`
        [B, rounds, slots] int, `sample` a python bool.  All three are python-level or
        whole-tensor: no branch here reads a tensor VALUE."""
        batch = support.size(0)
        present = _prefix_presence(batch=batch, positions=self.code_count,
                                   device=support.device, active_codes=active_codes)

        prior_vectors, prior_presence = [], []
        logits_by_round, codes_by_round, queries_by_round = [], [], []
        selected_by_round, straight_through_by_round = [], []
        codebook_losses, commitment_losses = [], []

        base_slots = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        for r in range(self.rounds):
            # --- fresh queries from the COMPLETE source support, every round -------------
            query = base_slots + self.round_embeddings[r]
            query = query + self.support_attention[r](query, support, key_mask=source_present)
            if prior_vectors:
                # --- and from explicitly-present codes of rounds < r ONLY ----------------
                prior = torch.cat(prior_vectors, dim=1)
                prior_mask = torch.cat(prior_presence, dim=1)
                query = query + self.prior_attention[r](query, prior, key_mask=prior_mask)
            query = self.attention_norms[r](query)
            query = query + self.feed_forwards[r](self.feed_forward_norms[r](query))
            code_query = self.query_norm(self.query_to_code(query))

            # --- selection: 2 q.t - ||t||^2 is argmin ||q - t||^2 up to a q-only constant -
            table = self._effective_table(r)
            table_norm_squared = table.float().square().sum(dim=-1)
            score = 2.0 * torch.einsum("bsd,skd->bsk", code_query.float(), table.float())
            score = score - table_norm_squared.unsqueeze(0)
            if self.code_bias is not None:
                score = score + self.code_bias[r].unsqueeze(0)

            if teacher_codes is not None:
                codes = teacher_codes[:, r].to(torch.int64)
            elif sample:
                probabilities = score.float().softmax(dim=-1)
                codes = torch.multinomial(
                    probabilities.reshape(-1, self.codebook_size), 1, generator=generator,
                ).reshape(batch, self.slots)
            else:
                codes = score.argmax(dim=-1)

            gather_index = codes[..., None, None].expand(
                batch, self.slots, 1, self.code_dimension)
            selected = table.unsqueeze(0).expand(batch, -1, -1, -1).gather(
                2, gather_index).squeeze(2)
            straight_through = code_query + (selected - code_query).detach()

            begin = r * self.slots
            round_present = present[:, begin:begin + self.slots]
            normalizer = round_present.sum().clamp_min(1).to(torch.float32)
            weight = round_present.unsqueeze(-1).to(torch.float32)
            codebook_losses.append(
                ((selected - code_query.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))
            commitment_losses.append(
                ((code_query - selected.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))

            prior_vectors.append(
                self.code_to_model(straight_through)
                + self.slot_queries.unsqueeze(0)
                + self.round_embeddings[r])
            prior_presence.append(round_present)
            logits_by_round.append(score)
            codes_by_round.append(codes)
            queries_by_round.append(code_query)
            selected_by_round.append(selected)
            straight_through_by_round.append(straight_through)

        return QuantizedCodes(
            codes=torch.stack(codes_by_round, dim=1),
            present=present.reshape(batch, self.rounds, self.slots),
            logits=torch.stack(logits_by_round, dim=1),
            queries=torch.stack(queries_by_round, dim=1),
            selected_vectors=torch.stack(selected_by_round, dim=1),
            straight_through_vectors=torch.stack(straight_through_by_round, dim=1),
            # UNWEIGHTED (deviation 2): the weights ride in SRVQOutput.loss_terms.
            codebook_loss=torch.stack(codebook_losses).mean(),
            commitment_loss=torch.stack(commitment_losses).mean(),
        )

    def lookup(self, codes):
        """[B, rounds, slots] int64 -> [B, rounds, slots, code_dimension] table rows.

        The codes-only path: reconstruct from ids alone, with no encoder and no support."""
        batch = codes.size(0)
        index = codes.to(torch.int64)[..., None, None].expand(
            batch, self.rounds, self.slots, 1, self.code_dimension)
        # THE SAME TABLE THE ENCODER SELECTED FROM.  The reference's `get_codebook_entry`
        # returns `self.embedding(indices)` -- the FROZEN basis, un-transformed -- which is
        # a bug there and would be a much worse one here, because this is the path
        # `decode_from_code_tokens` uses to render a t5's emitted code stream: the decoder
        # would be handed vectors the quantizer never produced.
        full = torch.stack([self._effective_table(r) for r in range(self.rounds)], dim=0)
        table = full.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        return table.gather(3, index).squeeze(3)


# ============================================================================================
# the reconstruction decoder
# ============================================================================================

class _CodeConditionedDecoder(nn.Module):
    """Tile queries decode the explicit code prefix.  Reference: `CodeConditionedDecoder`,
    plus self-attention among target queries and configurable depth (deviation 5)."""

    def __init__(self, *, rounds, slots, code_dimension, target_tokens, target_features,
                 width, heads, ff_mult, layers, norm_kind):
        super().__init__()
        self.rounds, self.slots = rounds, slots
        self.code_count = rounds * slots
        self.target_tokens, self.target_features = target_tokens, target_features
        self.width = width
        self.code_projection = nn.Linear(code_dimension, width, bias=False)
        self.code_positions = nn.Parameter(torch.empty(rounds, slots, width))
        self.target_queries = nn.Parameter(torch.empty(target_tokens, width))
        self.self_attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.self_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.cross_attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.cross_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.ff = nn.ModuleList(_SwiGLUFeedForward(width, ff_mult) for _ in range(layers))
        self.ff_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.output_norm = getnorm(norm_kind, shape=width)
        self.output = nn.Linear(width, target_features, bias=True)
        nn.init.normal_(self.code_positions, std=width ** -0.5)
        nn.init.normal_(self.target_queries, std=width ** -0.5)

    def forward(self, code_vectors, present):
        # code_vectors [B, rounds, slots, code_dimension]; present [B, rounds, slots] bool.
        batch = code_vectors.size(0)
        codes = self.code_projection(code_vectors) + self.code_positions.unsqueeze(0)
        codes = codes.reshape(batch, self.code_count, self.width)
        key_mask = present.reshape(batch, self.code_count)
        x = self.target_queries.unsqueeze(0).expand(batch, -1, -1)
        for sa, sn, ca, cn, ff, fn in zip(self.self_attn, self.self_norms, self.cross_attn,
                                          self.cross_norms, self.ff, self.ff_norms):
            h = sn(x)
            x = x + sa(h, h, key_mask=None)
            x = x + ca(cn(x), codes, key_mask=key_mask)
            x = x + ff(fn(x))
        return self.output(self.output_norm(x))


# ============================================================================================
# the codec
# ============================================================================================

class SRVQCodec(nn.Module):
    """The canonical tokenizer: raster bits -> code ids -> raster bits.

    Config is the nested `srvq` block; see srvq_schema.SRVQ_SCHEMA for every key, its type,
    range, default and doc.  Every value is read here by VALUE through config_utils, at
    construction, once."""

    # THE TELEMETRY CONTRACT, stated once so the trainer routes by NAME rather than by
    # inspecting a shape every step.  The scalar half goes to loader.DeferredScalarLog
    # (one log column each); the array half is [rounds, slots] except util_frac_round,
    # which is [rounds], and goes to loader.DeferredArrayLog.  tests/test_srvq.py asserts
    # these two tuples partition an actual forward's telemetry dict AND that every entry
    # has the declared rank -- a split that drifts from the thing it splits is a log file
    # full of zeros with nothing to say so.
    TELEMETRY_SCALAR_KEYS = (
        "srvq/util_frac", "srvq/perplexity", "srvq/dead_codes", "srvq/batch_perplexity",
        "srvq/recon_bit_error", "srvq/recon_ink_recall", "srvq/recon_ink_precision",
        "srvq/active_code_frac",
    )
    TELEMETRY_ARRAY_KEYS = (
        "srvq/util_frac_slot", "srvq/perplexity_slot", "srvq/dead_codes_slot",
        "srvq/batch_perplexity_slot", "srvq/util_frac_round",
    )

    def __init__(self, config: Mapping):
        super().__init__()
        self.config = dict(config)
        c = self.config

        self.page_h = cfg_get(c, "page_height", 30, types=int)
        self.page_w = cfg_get(c, "page_width", 128, types=int)
        self.tile_h = cfg_get(c, "tile_height", 30, types=int)
        self.tile_w = cfg_get(c, "tile_width", 1, types=int)
        if self.page_h % self.tile_h or self.page_w % self.tile_w:
            raise ConfigError(
                f"srvq tile {self.tile_h}x{self.tile_w} does not divide the page "
                f"{self.page_h}x{self.page_w}")
        self.grid_h, self.grid_w = self.page_h // self.tile_h, self.page_w // self.tile_w
        self.tokens = self.grid_h * self.grid_w
        self.features = self.tile_h * self.tile_w

        self.width = cfg_get(c, "width", types=int)
        self.heads = cfg_get(c, "heads", types=int)
        self.ff_mult = cfg_get(c, "ff_mult", 4, types=int)
        self.slots = cfg_get(c, "slots", types=int)
        self.rounds = cfg_get(c, "rounds", types=int)
        self.code_count = self.slots * self.rounds
        self.codebook_size = cfg_get(c, "codebook_size", types=int)
        self.code_dimension = cfg_get(c, "code_dimension", types=int)
        self.code_token_base = cfg_get(c, "code_token_base", 0, types=int)
        norm_kind = cfg_choice(c, "norm", NORM_KINDS, default="rmsnorm")
        selection = cfg_choice(c, "selection", SELECTION_KINDS, default="nearest")
        # SimVQ, arXiv:2411.02038.  DEFAULT OFF and bit-identical when off; see the SIMVQ
        # block in SupportConditionedRVQ.  Not `required=True` in the schema, unlike the
        # keys around it, for one stated reason: the two shipped srvq configs predate it
        # and requiring it would invalidate every config file this addition does not touch.
        self.simvq = cfg_choice(c, "simvq", SIMVQ_KINDS, default="off")

        self.encoder = _SupportEncoder(
            tokens=self.tokens, features=self.features, width=self.width, heads=self.heads,
            layers=cfg_get(c, "encoder_layers", types=int), ff_mult=self.ff_mult,
            norm_kind=norm_kind, causal=cfg_flag(c, "encoder_causal", default=False))
        self.quantizer = SupportConditionedRVQ(
            width=self.width, heads=self.heads, ff_mult=self.ff_mult, slots=self.slots,
            rounds=self.rounds, codebook_size=self.codebook_size,
            code_dimension=self.code_dimension, selection=selection, norm_kind=norm_kind,
            simvq=self.simvq)
        self.decoder = _CodeConditionedDecoder(
            rounds=self.rounds, slots=self.slots, code_dimension=self.code_dimension,
            target_tokens=self.tokens, target_features=self.features, width=self.width,
            heads=self.heads, ff_mult=self.ff_mult,
            layers=cfg_get(c, "decoder_layers", 2, types=int), norm_kind=norm_kind)

        # --- objective weights: they travel with their terms, never folded in -------------
        self.reconstruction_weight = float(cfg_get(c, "reconstruction_weight", 1.0,
                                                   types=(int, float)))
        self.codebook_weight = float(cfg_get(c, "codebook_weight", 1.0, types=(int, float)))
        self.commitment_weight = float(cfg_get(c, "commitment_weight", 0.25,
                                               types=(int, float)))
        # ink is ~7-20% of pixels; an unweighted BCE is minimized fastest by predicting
        # blank.  pos_weight is the standard, documented correction and is a config key so
        # its value is never implicit.  1.0 disables it.
        self.ink_pos_weight = float(cfg_get(c, "ink_pos_weight", 1.0, types=(int, float)))
        if self.ink_pos_weight <= 0.0:
            raise ConfigError("srvq ink_pos_weight must be > 0")
        # THE DECISION THRESHOLD IS NOT ZERO WHEN pos_weight IS NOT ONE.
        # BCE-with-logits under pos_weight w is minimized at sigma(z) = w*p / (w*p + 1 - p),
        # so the ink/no-ink decision "p > 0.5" is "z > ln(w)", not "z > 0".  Thresholding at
        # 0 with w = 4 declares ink whenever p > 0.2, which inflates recall, deflates
        # precision, and reports a bit error that is not the bit error the objective was
        # trained to minimize.  Every threshold in this file -- telemetry and the render
        # path alike -- uses this one number, so they cannot disagree.
        self.decision_logit = math.log(self.ink_pos_weight)

        # --- presence-prefix curriculum ---------------------------------------------------
        self.prefix_granularity = cfg_choice(c, "prefix_depth_granularity",
                                             PREFIX_GRANULARITY_KINDS, default="round")
        probs = cfg_get(c, "prefix_depth_probabilities", types=list)
        expected = self.rounds if self.prefix_granularity == "round" else self.code_count
        if len(probs) != expected:
            raise ConfigError(
                f"srvq prefix_depth_probabilities has {len(probs)} entries; with "
                f"prefix_depth_granularity={self.prefix_granularity!r} it must have "
                f"{expected} (rounds={self.rounds}, code_count={self.code_count})")
        if any((not isinstance(p, (int, float))) or isinstance(p, bool) or p < 0
               for p in probs):
            raise ConfigError("srvq prefix_depth_probabilities must be non-negative numbers")
        if float(sum(probs)) <= 0.0:
            raise ConfigError(
                "srvq prefix_depth_probabilities sum to 0; every prefix depth would be "
                "impossible and torch.multinomial would raise on the first step")
        self.register_buffer("prefix_depth_probabilities",
                             torch.tensor([float(p) for p in probs], dtype=torch.float32),
                             persistent=False)

        # --- utilization telemetry.  INSTRUMENT, NOT CONTROLLER --------------------------
        # Nothing in any forward path reads this buffer, and no parameter is ever written
        # from it.  See the header: there is no anti-collapse machinery in this file.
        self.utilization_ema_decay = float(cfg_get(c, "utilization_ema_decay", 0.99,
                                                   types=(int, float)))
        if not 0.0 <= self.utilization_ema_decay < 1.0:
            raise ConfigError("srvq utilization_ema_decay must be in [0, 1)")
        self.dead_code_threshold = float(cfg_get(c, "dead_code_threshold", 1e-3,
                                                 types=(int, float)))
        self.register_buffer(
            "code_usage_ema",
            torch.zeros(self.rounds, self.slots, self.codebook_size, dtype=torch.float32),
            persistent=True)

        # every shape assertion this module could ever want lives here, at construction.
        if self.width % self.heads:
            raise ConfigError(f"srvq width {self.width} not divisible by heads {self.heads}")
        if self.code_token_base < 0:
            raise ConfigError("srvq code_token_base must be >= 0")

    # -- shape helpers ---------------------------------------------------------------------

    def telemetry_array_shapes(self):
        """{name: shape} for TELEMETRY_ARRAY_KEYS, so the array sidecar can size its
        pinned buffer at construction rather than from the first batch it happens to
        see."""
        return {k: ((self.rounds,) if k == "srvq/util_frac_round"
                    else (self.rounds, self.slots))
                for k in self.TELEMETRY_ARRAY_KEYS}

    def predict_ink(self, logits):
        """reconstruction logits -> bool ink decision, at the objective's OWN threshold.

        `logits > self.decision_logit`, i.e. ln(ink_pos_weight), not 0. See the note beside
        `decision_logit` in __init__: with pos_weight w, thresholding at 0 declares ink at
        posterior p > 1/(1+w), and every reported precision/recall/bit-error would be that
        of a decision rule the objective never optimized."""
        return logits > self.decision_logit

    def raster_to_support(self, bits):
        """[B, page_h, page_w] -> [B, tokens, features].  Tile-major, row-major within tile."""
        b = bits.size(0)
        x = bits.reshape(b, self.grid_h, self.tile_h, self.grid_w, self.tile_w)
        x = x.permute(0, 1, 3, 2, 4).reshape(b, self.tokens, self.features)
        return x

    def support_to_raster(self, tiles):
        """[B, tokens, features] -> [B, page_h, page_w].  Inverse of raster_to_support."""
        b = tiles.size(0)
        x = tiles.reshape(b, self.grid_h, self.grid_w, self.tile_h, self.tile_w)
        x = x.permute(0, 1, 3, 2, 4).reshape(b, self.page_h, self.page_w)
        return x

    def sample_active_codes(self, batch, *, device=None, generator=None):
        """Draw explicit nested-prefix lengths from the configured distribution -> [B] int64.

        Reference: `SRVQChannel.sample_active_codes`.  The `+1` (and, at round granularity,
        the `*slots`) is what guarantees active_codes >= 1, which is what keeps the
        prior-code attention from ever seeing a fully masked key row.  Called by the
        TRAINER, once per step, outside the compiled region; it allocates a [B] device
        tensor and syncs nothing."""
        p = self.prefix_depth_probabilities
        if device is not None and p.device != device:
            p = p.to(device)
        drawn = torch.multinomial(p, batch, replacement=True, generator=generator)
        if self.prefix_granularity == "round":
            return (drawn + 1) * self.slots
        return drawn + 1

    def build_decoder_stream(self, code_tokens, *, seq_len, pad_token_id, eos_token_id,
                             active_codes=None):
        """[B, code_count] code ids -> (targets, decoder_input_ids), both [B, seq_len] int64.

        THIS IS THE SEAM WHERE A TARGET STOPS BEING DATA.  Under the analytic tokenizer the
        decoder targets were a column of the npz; here they are an argmax over this
        module's own parameters, rebuilt every step.  The row is laid out exactly as
        `paired_loader`'s is, so every mask, every convention and every downstream assert
        keeps meaning what it meant:

            targets            [ c_0 ... c_{n-1}  eos  pad ... ]
            decoder_input_ids  [ pad  c_0 ... c_{n-1}  eos  pad ... ]

        i.e. decoder_input_ids is targets rolled right by one with a pad rolled in, which is
        `t5_utils`' convention and the "position 0's decoder input is the rolled-in pad"
        invariant that mtp_head._select_anchors depends on (it forces anchors >= 1 so that
        no attention row is fully masked).  Padding is trailing-only, which is the other
        invariant paired_loader.validate_decoder_pad_convention exists to pin.

        `active_codes` [B] is the presence prefix the curriculum drew.  n = active_codes
        TRUNCATES the target row to the depth the codec was actually run at.  That is not
        cosmetic: with a prefix draw, rounds >= the drawn depth were computed but declared
        absent, the decoder never consumed them and the reconstruction loss never saw them,
        so their argmax ids are not the ids a full-depth encode would have produced.
        Training the trunk to predict them would be training it on noise.  None = every
        code present, the full 'code_count' row.

        Static shapes, tensor-only, no host sync and no python branch on a tensor value.
        The one python comparison is `seq_len` against `code_count`, two construction-time
        ints -- the same kind of check mtp_head.forward makes on len(borrowed_kvs)."""
        if seq_len < self.code_count + 2:
            raise ConfigError(
                f"seq_len {seq_len} cannot hold the decoder row: 1 rolled-in pad + "
                f"code_count {self.code_count} codes + 1 eos = {self.code_count + 2}")
        b, dev = code_tokens.size(0), code_tokens.device
        codes = code_tokens.to(torch.int64)
        body = torch.cat(
            [codes, torch.full((b, seq_len - self.code_count), pad_token_id,
                               dtype=torch.int64, device=dev)], dim=1)
        if active_codes is None:
            n = torch.full((b, 1), self.code_count, dtype=torch.int64, device=dev)
        else:
            n = active_codes.to(device=dev, dtype=torch.int64).reshape(b, 1)
        pos = torch.arange(seq_len, device=dev)[None, :]
        targets = torch.where(pos < n, body,
                              torch.full_like(body, pad_token_id))
        targets = torch.where(pos == n, torch.full_like(body, eos_token_id), targets)
        # roll right by one with a pad rolled in. written as a cat rather than
        # torch.roll + an in-place write to column 0, which is the same row without the
        # mutation -- and without depending on the last column happening to be pad.
        decoder_input_ids = torch.cat(
            [torch.full((b, 1), pad_token_id, dtype=torch.int64, device=dev),
             targets[:, :-1]], dim=1)
        return targets, decoder_input_ids

    # -- telemetry --------------------------------------------------------------------------

    @torch.no_grad()
    def _update_and_report_utilization(self, codes, present):
        """codes/present [B, rounds, slots] -> detached device tensors.  No sync, no format.

        `present` matters: a code position that the presence prefix declared absent was
        still ARGMAXed (slots in a round are computed jointly), and counting it would
        overstate utilization at shallow prefix depths."""
        rs, k = self.rounds * self.slots, self.codebook_size
        flat = codes.reshape(-1, rs).transpose(0, 1).contiguous()          # [R*S, B]
        w = present.reshape(-1, rs).transpose(0, 1).to(torch.float32)      # [R*S, B]
        counts = torch.zeros(rs, k, dtype=torch.float32, device=codes.device)
        counts.scatter_add_(1, flat, w)

        batch_p = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
        batch_perplexity = torch.exp(
            -(batch_p * torch.log(batch_p.clamp_min(1e-12))).sum(dim=1))

        # EVAL BATCHES DO NOT MOVE THE EMA. d = 1.0 leaves the buffer exactly as it was
        # (mul by 1, add with alpha 0) while still reporting the window and this batch's
        # own perplexity, so a validation pass reads the instrument without writing to it.
        # written as a value rather than a branch: same kernels either way, nothing to
        # recompile, and no path where the update is silently skipped in training.
        d = self.utilization_ema_decay if self.training else 1.0
        self.code_usage_ema.mul_(d).add_(counts.reshape(self.rounds, self.slots, k),
                                         alpha=1.0 - d)
        ema = self.code_usage_ema
        ema_p = ema / ema.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        perplexity = torch.exp(-(ema_p * torch.log(ema_p.clamp_min(1e-12))).sum(dim=-1))
        alive = ema > self.dead_code_threshold
        util_slot = alive.to(torch.float32).mean(dim=-1)                   # [R, S]
        dead_slot = (~alive).sum(dim=-1).to(torch.float32)                 # [R, S]
        return {
            "srvq/util_frac_slot": util_slot,
            "srvq/util_frac_round": util_slot.mean(dim=-1),
            "srvq/util_frac": util_slot.mean(),
            "srvq/perplexity_slot": perplexity,
            "srvq/perplexity": perplexity.mean(),
            "srvq/dead_codes_slot": dead_slot,
            "srvq/dead_codes": dead_slot.sum(),
            "srvq/batch_perplexity_slot": batch_perplexity.reshape(self.rounds, self.slots),
            "srvq/batch_perplexity": batch_perplexity.mean(),
        }

    # -- forward ----------------------------------------------------------------------------

    def forward(self, bits, *, active_codes=None, teacher_codes=None, sample=False,
                generator=None, source_present=None):
        """bits [B, page_h, page_w] float, 1.0 = ink.  Returns SRVQOutput.

        `source_present` defaults to all-true: the raster is a fixed 128x30 page and every
        tile token is real.  It is kept as an argument for faithfulness to the reference and
        because a future variable-width page would need it."""
        batch = bits.size(0)
        support_in = self.raster_to_support(bits)
        if source_present is None:
            source_present = torch.ones((batch, self.tokens), dtype=torch.bool,
                                        device=bits.device)
        support = self.encoder(support_in, source_present)
        q = self.quantizer(support, source_present=source_present,
                           active_codes=active_codes, teacher_codes=teacher_codes,
                           sample=sample, generator=generator)

        recon_tiles = self.decoder(q.straight_through_vectors, q.present)
        recon = self.support_to_raster(recon_tiles)

        pos_weight = None
        if self.ink_pos_weight != 1.0:
            pos_weight = torch.tensor(self.ink_pos_weight, device=bits.device,
                                      dtype=torch.float32)
        recon_loss = F.binary_cross_entropy_with_logits(
            recon.float(), bits.float(), pos_weight=pos_weight)

        loss_terms = {
            "srvq_recon": (recon_loss, self.reconstruction_weight),
            "srvq_codebook": (q.codebook_loss, self.codebook_weight),
            "srvq_commit": (q.commitment_loss, self.commitment_weight),
        }
        telemetry = dict(self._update_and_report_utilization(q.codes, q.present))
        with torch.no_grad():
            pred = self.predict_ink(recon)
            ink = bits > 0
            hit = (pred & ink).sum().to(torch.float32)
            telemetry["srvq/recon_bit_error"] = (pred != ink).to(torch.float32).mean()
            telemetry["srvq/recon_ink_recall"] = hit / ink.sum().to(torch.float32).clamp_min(1.0)
            telemetry["srvq/recon_ink_precision"] = \
                hit / pred.sum().to(torch.float32).clamp_min(1.0)
            telemetry["srvq/active_code_frac"] = q.present.to(torch.float32).mean()

        return SRVQOutput(
            quantized=q,
            code_tokens=q.codes.reshape(batch, self.code_count) + self.code_token_base,
            code_present=q.present.reshape(batch, self.code_count),
            reconstruction_logits=recon,
            # {name: (tensor, weight)} -- LossBundle.aux shape, nothing pre-weighted.
            loss_terms=loss_terms,
            telemetry=telemetry,
        )

    # -- the codes-only reconstruction path (sampling / rendering) --------------------------

    def decode_from_code_tokens(self, code_tokens, *, present=None):
        """[B, code_count] vocab ids (as the t5 decoder emits them) -> [B, 30, 128] logits.

        This is what a `sample_image_t5.py`-style renderer calls: no encoder, no support,
        no ground-truth raster.  `present` [B, code_count] bool defaults to all-true; pass a
        prefix mask to render a truncated code stream (the presence-prefix curriculum is
        exactly what makes that meaningful)."""
        batch = code_tokens.size(0)
        codes = (code_tokens.to(torch.int64) - self.code_token_base).reshape(
            batch, self.rounds, self.slots)
        if present is None:
            present = torch.ones((batch, self.rounds, self.slots), dtype=torch.bool,
                                 device=code_tokens.device)
        else:
            present = present.reshape(batch, self.rounds, self.slots)
        vectors = self.quantizer.lookup(codes)
        return self.support_to_raster(self.decoder(vectors, present))

    def decode_to_image_tokens(self, code_tokens, *, present=None):
        """[B, code_count] vocab ids -> [B, 480] legacy image-token rows.

        The bridge back to the existing renderer: sample_image_t5.py unpacks exactly this
        format.  Thresholded by `predict_ink`, i.e. at ln(ink_pos_weight) -- the same
        decision the telemetry reports, so a rendered page and a reported bit error can
        never be two different pages."""
        logits = self.decode_from_code_tokens(code_tokens, present=present)
        return pack_bits_to_image_tokens(self.predict_ink(logits))
