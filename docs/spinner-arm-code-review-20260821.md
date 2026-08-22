# Code review: the transformer arm vs the spinner probe lineage

Ordered review, 2026-08-21. Question: did the replication ignore and
duplicate the prior script, or deform/delete data-type features
without warrant? Answer: BOTH, in one tool.

## The lineage's data flow (render_spinner_ztc_probe.py, 08-20)

One streaming loop over the FULL 192-frame schedule; per frame:
render -> analyze -> field/ZTC -> embed/unembed sandwich ->
synthesize -> write_frame into PERSISTENT ffmpeg sinks (four videos:
input, input-ZTC, autoembed, autoembed-ZTC). No frame stack ever
materialized; VIDEO is the output type of every case, at no network
training. The video machinery (open_encoder/write_frame) is ~30 lines
and shared.

## What the new arm did (spinner_random_transformer_arm.py, 78f913c3)

- DEFORMED THE TYPE: reduced the time series to three poses
  (_POSES = (0, 24, 80)), saved .pt stills and JSON, opened no video
  sink -- while importing synthesize() from the very module whose
  open_encoder sat 90 lines above it. The chirplet time series has no
  mapping to integrated stills; the tool deleted the axis under study.
  This tool-level deformation then propagated into review (the
  contact-sheet type error) until the user caught it.
- IGNORED AND DUPLICATED: re-implemented Morton packing
  (morton_order/pack_document/unpack_details) locally; a third packing
  copy now exists across the probe family (base, gauged-carrier, arm).
  Consolidation item.
- What it did right: imported analyze/render_board/synthesize rather
  than forking them; used the real purged backbone with its real band
  mask and rotary basis.

## Remediation (committed with this review)

The arm now streams the FULL schedule through the random backbone and
out through the same ffmpeg sinks as every other case, producing
autoencode.mp4 and autoencode_ztc.mp4 (mid-anchor ZTC of the
autoencoded output, matching autoembed_ztc semantics); the per-pose
spectra/cosines are measured from the same stream at the measurement
poses (one data flow, measured where it flows). The three-case video
family (input / autoembed / autoencode) is restored. Packing
consolidation deferred as a named item, not silently done.

## Review rule extracted

A tool that consumes a time series and emits stills has changed the
experiment's type; type-preservation of inputs and outputs is part of
what "replication" means, and any reduction (poses instead of
schedule, stills instead of video) must be declared as a reduction in
the report, never silently substituted.
