"""Device-fact authority for the RTX 5090-class fleet.

Every number that is a fact about the GPU itself lives here, so a device
swap (e.g. onto the ws-3/ws-4 RTX PRO 6000 bonus pair) is a one-file
edit instead of a hunt across the certificate, counterfactual, and
backend modules. Consumers: crush_certificate (cache/occupancy bounds),
inductor_counterfactual (fp8 authorization ridge; it re-exports
BF16_RIDGE_FLOPS_PER_BYTE for typed_backend's existing import).
"""

from __future__ import annotations

L2_BYTES = 96 * (1 << 20)      # RTX 5090 class
SMEM_BYTES = 227 * (1 << 10)   # per-SM usable shared (sm_120)
BOUNDARY_US = 3.0              # conservative per-kernel launch+drain estimate
BF16_RIDGE_FLOPS_PER_BYTE = 117.0  # ~209 TF/s over ~1.79 TB/s (device bf16 dense)
RIDGE_MARGIN = 2.0             # fp8 authorization: intensity must clear margin x ridge

# Seam economics: closing one open producer->consumer seam saves the
# intermediate's write+readback traffic plus one kernel launch boundary.
HBM_BW_BYTES_PER_US = 1.79e6   # ~1.79 TB/s device bandwidth
MIN_SEAM_SAVED_US = 25.0       # authorize fusion only above this predicted saving

# fp8 authorization: minimum Inductor-estimated GEMM runtime that can
# amortize dynamic quantization (the live fp8 gate's contract).
FP8_MIN_EST_RUNTIME_S = 5e-5
