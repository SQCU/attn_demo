# Spacetime transport codec: registered predictions and results

Construction (the combined wavelet + 2-space + time-series coder): per
frame, canonicalize by the exact pose gauge (lattice permutation);
temporal predict = previous RECONSTRUCTED canonical frame (closed-loop
DPCM: the decoder owns the same state; frame 0 is intra); code the
INNOVATION (canonical delta) with the lifting analysis; ZTC-truncate
the innovation at a real budget; reconstruct by
accumulate-and-ungauge; stream.  No dense per-frame re-encoding in the
combined arm.

Arms (all rendered as video, full 192-frame schedule, 256 px, 6
levels): (a) dense identity per-frame; (b) dense pose-gauged
per-frame; (c) COMBINED gauge + temporal innovation; (d) wrong-gauge
(theta, shear scaled 0.7) + temporal innovation, self-consistent codec
— the honest negative: mis-canonicalization makes the canonical scene
move, innovations large, truncation bites, reconstruction should
visibly ghost/smear.

Truncation rule: threshold_t = mid-anchor epsilon (3e-2) times the rms
of frame t's IDENTITY dense document (absolute reference — a
per-innovation relative rms would keep noise cells); per arm keep
cells with descendant-max above threshold_t, capped at budget B by
top-B.  B = the knee of arm (a)'s per-frame natural retained series =
its minimum over the schedule (guarantees truncation drops rows in
every arm at every frame but the argmin).  Approximation planes ride
uncapped in every arm (same carrier both sides).  Gauge program rate:
2 scalars/frame, reported alongside row totals.

## Registered predictions (frozen before any run)

- P-T1: total retained rows over the video for (c) <= (a)/10 AND
  <= (b)/10 (canonical scene static up to resampling residue), gauge
  program counted (2 scalars/frame).
- P-T2: (d) visibly and numerically WORSE than (a): mean pixel MSE and
  mean hist-W1 both strictly greater; kymographs show
  ghosting/smearing absent from (a) — the wrong gauge finally costs
  on screen.
- P-T3: (c) at its collapsed rate matches (a) at FULL rate within
  noise: mean MSE of (c) within 2x of uncapped-(a)'s mean MSE;
  reported as quality-vs-total-rows points per arm (a, a_full, b, c,
  d).

Videos: dense_identity, dense_gauged, spacetime, spacetime_wrong (+
gt); mirror figures/evidence_mirror/spacetime_transport/; kymographs
viewed before verdicts; bytes + encoder identity recorded; per-frame
MSE/W1/retained series figures.

## Results (192 frames, ws-2; kymographs viewed before verdicts)

| pred | verdict | measured |
|---|---|---|
| P-T1 | REFUTED | totals: a 82,900 / b 102,864 / c 90,248 / d 83,843 (+384 gauge scalars); a/c = 0.92, b/c = 1.14 — no collapse |
| P-T2 | CONFIRMED | d MSE 0.0884 > a 0.0456; d W1 0.0904 > a 0.0554; kymograph: severe ghosting/smearing in (d) — doubled, washed trajectories — absent from (a) |
| P-T3 | REFUTED | a_full is effectively lossless at its natural rate (MSE 1.6e-30, 745,835 rows); c at 90,248 rows has MSE 0.0184 — not within 2x |

Quality-vs-total-rows points (mean pixel MSE / mean hist-W1):
a_full (745,835; 1.6e-30 / 0.00064), b (102,864; 0.0093 / 0.0188),
c (90,248; 0.0184 / 0.0147), a (82,900; 0.0456 / 0.0554),
d (83,843; 0.0884 / 0.0904).  Budget (knee of arm (a)) = 428
rows/frame; natural series 428-4,402.

Mechanism findings:
1. P-T1's premise failed at the resampling residue: the canonical
   scene is static only to per-frame re-rounding of the shear shifts
   (+-1 px row jitter whose pattern CHANGES per frame), and that jitter
   is dense across cell borders, so the closed-loop innovation retains
   ~470 cells/frame at the absolute threshold — the cap, not the
   scene, set the rate.  The un-run fix direction (not registered, not
   scored): predict by re-gauging the previous reconstruction into the
   current canonical grid (compose invert_passes(prev) with current
   passes) so both prediction and target share the CURRENT frame's
   rounding pattern.
2. The wrong gauge finally costs on screen: closed-loop accumulation
   under mis-canonicalization converts gauge error into visible
   ghosting (P-T2) — the honest negative the dense arms could not
   render.
3. At matched capped rate the ordering is b < c < a < d on MSE:
   pose-gauged DENSE coding is the strongest 428-row arm on this
   content (canonicalization concentrates support enough that dense
   re-coding beats jittered innovation coding), while (c) wins on
   hist-W1.  Rate-quality dominance of the combined arm over dense
   identity holds (c beats a on both metrics at comparable rows) —
   but not over (b), and not at collapsed rate.

Video inventory (ws-2 encoder; mirrored under
figures/evidence_mirror/spacetime_transport/videos/): gt 963,005 B;
dense_identity 414,317 B; dense_gauged 1,279,388 B; spacetime
1,901,189 B; spacetime_wrong 3,524,282 B.  Kymographs (viewed) under
.../kymographs/: (c) crisp chirp trajectories near gt with edge
speckle; (a) dropout banding and lost curvature detail; (d) doubled,
washed, ghosted trajectories.  Receipt: spacetime_receipt.json
(mirrored).
