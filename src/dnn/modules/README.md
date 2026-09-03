# Task-basis DNN modules

This package contains the one shared SiT model for literal task-basis
documents. Source configuration, source analysis, basis construction,
generalized-Morton ordering, coefficient selection, and primary metrics remain
outside the model. They reach the model through the coefficient-processing
products exported by `src.data.header`.

Every coefficient row crosses the neural boundary at model rank `H` through
the shared task-basis embedding and unembedding. Runtime coefficient value
width is a property of the row relation, not a model family, refinement axis,
fixed brick width, or attention-context multiplier. Audio, Haar, motion, and
pulse-echo documents therefore use the same encoder, decoder, transformer, and
execution operations.

## Public model surface

`src.dnn.modules` lazily exports:

- `TaskBasisSpectralTokenizer`, the single model containing the shared encoder
  and decoder;
- `TaskBasisEncoder` and `TaskBasisDecoder`;
- `TaskBasisSITConfig` and `TaskBasisTransformerConfig`;
- the public preparation, embedding, bounded execution, finalization, and
  decoding operations listed in `src/dnn/modules/__init__.py`.

`embed_task_basis_rows` is the public neural coefficient-row embedding
identity. Model consumers must not introduce another source-specific or
coefficient-specific embedding path.

## Module ownership

- `task_basis_tokenizer.py` owns the one composed SiT model.
- `task_basis_encoder.py` owns literal metadata, graph-field, and coefficient
  row encoding modules.
- `task_basis_decoder.py` owns literal-prefix decoding and coefficient-row
  unembedding.
- `coefficient_projection.py` owns zero-intercept initialization and compact
  live-rectangle composition of the two shared production affine pairs during
  standalone autoembedding. This functional is explicitly Torch-BF16-only;
  input-quantizing projection backends are not affine substitutes.
- `task_basis_operations.py` owns named preparation and execution
  transformations, including bounded continuation, epsilon-ZTC spans, and the
  production embedding/unembedding path.
- `task_basis_tokenizer_config.py` owns the immutable model configuration
  products.
- `packed_causal_transformer.py` owns the shared packed causal transformer and
  its continuation/recomputation workspaces.
- `projected_attention_config.py` owns the one projected-attention operand
  product and construction used by both the shared backbone and epsilon-ZTC
  estimator; neither redeclares or repacks that attention configuration.
- `packed_literal_prefix.py` owns the ragged interleave of literal metadata
  tokens and continuous H-rank rows.
- `epsilon_ztc_estimator.py` owns the rank-generic, label-censored causal
  present-edge estimator and its field objectives.
- `task_basis_graph_field_rvq.py` quantizes the two causal graph metadata
  fields. It is not a coefficient codec or a second model path.
- `task_basis_metadata_types.py` and `packed_token_documents.py` own the packed
  discrete metadata-token relations.
- `capacity_execution.py` and `sparse_packed_attention.py` lower bounded
  ragged execution to compile-stable physical carriers and linear-storage
  causal attention geometry.
- `document_reductions.py` owns source-neutral packed document reductions.

## Architecture boundary

The package does not select a source, infer a basis from a modality or tensor
shape, reconstruct coefficient order, or define source rendering and metrics.
It does not admit alternate codec generations, source-specific models,
fixed-channel or fixed-brick architectures, compatibility aliases, private
Morton serializers, or parallel coefficient tokenizers. New source behavior
belongs in the source/configuration integration boundary and must continue to
lower to the existing literal geometry and `PackedBasisRows` relations.

Implementation-only products and workspaces remain in their owning modules.
The lazy package exports are the reviewable public model surface; adding a new
public model concept requires changing that surface rather than bypassing it
with an alternate import path.
