# Field prediction from the same available interval

## The question

A promotion of an enclosure can expose a later sample before finer detail
at an earlier one. The prediction cut must reveal both appearance and
change at coarse spatial supports across *one* available interval. It
cannot expose the true support pattern of its finer coefficients.

The testable prediction is that correctly aligned program, machine state
and sound reduce the cost of the next distinctions. For a random
description Y and contexts X,Z, the population gap at the optimal
conditional distributions is I(Y;Z|X). For fitted models the measured
difference in held-out bits is

    E log2 q(Y | X,Z) / p(Y | X)
      = I(Y;Z | X)
        + E KL2(P(Y|X) || p) - E KL2(P(Y|X,Z) || q).

Thus a negative difference is possible. An aligned versus shuffled comparison
under one fitted model asks a dependence question too. Swapping streams can
produce impossible combinations, so that contrast is a sensitivity measure.
Always charge placement and values, including the decision to end a suffix.
Report bits per common query, invalid probability and token perplexity.
Compare decodes with a zero-extension baseline and with the actual sensor
values. Distinguish representation error from error after synthesis.

## Source and coordinates

A recurrent rule table and separate private history generate a timed
PC01 program. The dispatch trace, mixed stereo and final rendered RGB
are observations. The interpreter is also compiled to LLVM bitcode. Its
embedded bytecode array can be recovered and reconstructed exactly. The
generic LLVM runtime, shader and DSP are shared environment. Program
rendering is a different functional from inverse field synthesis.

Let H be the existing spatial Haar transform, F the orthonormal time DFT
and D the diagonal unit chirp modulation of the same finite product.
For each spatial atom in a local observation block use

    C = F D H x,   g = F D 1,
    a = Re C[0] / Re g[0],   b[k] = C[k] - g[k] a.

Here 0 names temporal DC before fftshift. For rate one on the half-sample
grid, the denominator is positive. This is the response of one chirplet,
a nonuniform linear functional with weights proportional to cos(2πu²).
Re b[0] is forced by the change of coordinates and has no slot. A static
input makes every b vanish in exact arithmetic. Synthesis forms g a + b
and applies the shared inverse. Change includes flicker and occlusion as well
as transport. It does not identify a velocity. A motion-compensated predictor
would explicitly move reconstructed content. Complex coordinates of a real
signal can be redundant. Finite quantization can leave that real subspace.

Use (Y-128, (R-B)/2, G-Y), Y=(R+2G+B)/4. A is the spectrum of actual
stereo output. S describes changes between register observations. P is
the recoverable timed image of the machine. The audio and visual inverse
functions have no path to the program. Sensor time, arrival order, the
partial order of enclosing supports and a chosen legal serialization are
separate.

Use the same reader for writing ranks, arbitrary byte prefixes and sampled
IDs. For a remaining suffix of size N, zero closes it. Distances 1..15
are singleton alternatives. A larger g sends 12 + floor(log2 g) and its
offset in the clipped dyadic slab. A field of K retained nonzero values
therefore needs K value codes, K distances and at most one final seal.
A gap spends O(1 + log g) bits with bounded outer width in this format.
There is no decision per absent site. Re-encode the *decoded finite record*
to measure canonicality. Refitting a rounded inverse is a different map.

At a given spatial depth the three nonzero leading Haar quadrants are
addressed by the public schedule. The receiver can interpret a rank by
counting compatible suffixes. A fall to a lower level removes complete
refinements at every time in the interval. Only complete publication cuts
entail flushed sections. A missing interior of an unfinished section is
unknown. Beam restriction zeroes low magnitude bits outside a union of
requested supports and emits the remainder with the same writer. Every
overlapping tensor-product Haar atom and each contributing temporal
quadrature is needed for a protected pixel. A protected audio sample
requires the whole corresponding time-frequency block in this basis.
The equality reference is the full finite decode at the same precision.

## Execution placement

The experiment is owned here. The original interaction-net demonstration
is in the closure-bytecode history. The early laptop measurements used
the live extensions through e8d5331 and the decoder formerly in dff_sparsify
through c864ee3. They are exploratory provenance only. The two independent
processes lacked an aggregate memory policy. They were interrupted. Do
not pool those measurements with the tensor-parallel study.

Use a single model and one global ragged example order at a time across the
twelve M6s. All model comparisons use tensor parallelism of at least four.
Shard contractions and lookup channels. Sum their partial results before a
shared nonlinear operation. The reverse of fan-out sums its input gradients,
and a replicated residual gradient enters each partial contribution once.
Count a replicated parameter only once in the global gradient norm. Keep the
lookup operands prefix-derived. Keep bulk data binary. Configuration imports,
small manifests and receipts follow the existing repository publication law.
Bound data spans, retained allocator buffers and unresolved updates separately.
Report actual ranks, bytes, work and memory. A per-process allocator peak
alone misses cached storage, host memory and other processes.
