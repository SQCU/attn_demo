"""Single public surface for byte closures, acquisition and continuous models.

A declared byte stream can be read with the Python standard library and the
native core alone. Source transforms and the neural basis are loaded only
when explicitly requested.
"""
from .enclosure import (
    Assembly, Description, FilePrefix, Question, ReleaseReader, ReleaseWriter, Stage, SupportCounts,
    assemble, decode_tokens,
    deserialize_many, file_prefix, file_reader, serialize, serialize_many, sparse_rows,
)
from .enclosure_schema import Part, SparseBytes
from .reference_tokenizers import LeafTokenizer, train_leaf
from .ccc import CCC, Detokenizer, Observation, leaf_spans
from .enclosure_frames import Span, frame_parts, parse_frames, parse_spans, read_spans, restore_spans
from .enclosure_order import Axis, Point, Product, Transfer, order
from .enclosure_neighborhoods import (
    Neighborhood, coefficient_events, coefficient_matches, engram_keys,
)


def tokenize(data, kind="bytes", *, leaf=None, **parameters):
    """Map a source and its declared structure to CCC bytes."""
    return CCC(leaf).tokenize(data,kind,**parameters)


def detokenize(data, *, leaf=None):
    """Total CCC read. Use .outer() for bytes and closures or .project() for a complete record."""
    return CCC(leaf).detokenize(data)


def cca_tokenize_bytes(data):
    """Encode raw bytes via the CCA1 64-ary bit-vector pyramid algebra."""
    from .enclosure_order import native
    return native().cca_tokenize_bytes(data)


def cca_tokenize_stages(kind_tag, meta, stages):
    """Encode causal int64 stages via the CCA1 bit-vector pyramid + zigzag bit-packing."""
    from .enclosure_order import native
    return native().cca_tokenize_stages(kind_tag, meta, stages)


def cca_detokenize(wire):
    """Total POD pushdown transducer over all V* returning a flat preorder CCAForest."""
    from .enclosure_order import native
    return native().cca_detokenize(wire)


def cca_transducer():
    """Incremental streaming CCA1 POD transducer."""
    from .enclosure_order import native
    return native().CCATransducer()


def cca_vocab(ccv1_bytes):
    """Load a CCV1 dictionary for band-limited tropical (min, +) tiling."""
    from .enclosure_order import native
    vocab = native().CCAVocab()
    vocab.load_ccv1(ccv1_bytes)
    return vocab


def __getattr__(name):
    if name.startswith("_") and name!="__all__":
        raise AttributeError(name)
    if name in ("analyze_file","synthesize_file","video_fields","jpeg_preview"):
        from . import enclosure_files as module
    elif name in ("Beam","restrict_file"):
        from . import enclosure_focus as module
    elif name in ("PCM","wave_parts"):
        from . import enclosure_pcm as module
    elif name=="Video":
        from . import enclosure_video as module
    else:
        from . import _basis_header as module
    if name=="__all__":
        return list(dict.fromkeys([k for k in globals() if not k.startswith("_")] + [
            "analyze_file","synthesize_file","video_fields","jpeg_preview",
            "Beam","restrict_file","Video","PCM","wave_parts",*module.__all__]))
    value = getattr(module,name)
    globals()[name] = value
    return value
