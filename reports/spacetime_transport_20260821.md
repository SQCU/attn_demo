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

## Results

(scored below after the run; registrations above are frozen)
