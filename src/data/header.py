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
from .reference_tokenizers import LeafTokenizer, land_leaf, land_message, train_leaf
from .ccc import CCC, Detokenizer, Observation, leaf_spans
from .enclosure_frames import Span, frame_parts, parse_frames, parse_spans, read_spans, restore_spans
from .enclosure_order import Axis, Point, Product, Transfer, order
from .enclosure_neighborhoods import (
    Neighborhood, coefficient_events, coefficient_matches, engram_keys,
)


def tokenize(data, kind="bytes", *, leaf=None, disclosure="staged", **parameters):
    """Map a source and its declared structure to CCC bytes."""
    return CCC(leaf).tokenize(data,kind,disclosure=disclosure,**parameters)


def detokenize(data, *, leaf=None, credit=64<<20):
    """Total CCC read. Use .outer() for bytes and closures or .project() for a complete record."""
    return CCC(leaf).detokenize(data,credit=credit)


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
