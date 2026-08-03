# Spectral autoencoding data-module contract

The model definition owns one coefficient representation:

```text
model.coefficient_serialization
    transform
    levels
    cells_per_brick
    ordering
model.tokens_per_scale
model.cells_per_patch
```

The data configuration owns only content and sampling:

```text
data.source
data.config
```

`src.data.open_spectral_autoencoding_data_module` binds these independently.
It opens the selected content source with the model-owned serialization,
casts/repackages the returned coefficient documents into that serialization,
constructs scale-major Morton chunks, and returns both DNN transport values
and full-precision coefficient reconstruction targets.

Training, strict checkpoint evaluation, OCR/bitrate evaluation, sample
inspection, reference selection, and projection benchmarking all call the
same `SpectralAutoencodingDataModule.prepare(sample_keys)` operation. None of
those callers may reconstruct the basis, hierarchy, chunking, or target loss
contract from a source configuration.

Dragon views are sampled directly into the model-selected basis. Coefficient
archives are self-describing: every part declares its native transform,
ordering, and brick width. An archive that disagrees with the model is not
silently reinterpreted. In particular, the historical TinyStories CDF 9/7
archive is not accepted by the Haar model merely because it contains images
from the desired content distribution.

The physical batch remains ragged. Each source receives unrelated sample
identities, returns packed coefficient documents with independent layouts,
and the data module preserves their document offsets. No shape bucket or
stacked same-shape image batch is introduced by this contract.
