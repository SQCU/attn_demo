"""Source-specific authors of packed analytic document-scene operands.

These bindings stop at scene authorship. Sparse Haar/ZTC synthesis and
terminal viewing are shared operations in sibling modules.
"""

from .checkerboard import binding as checkerboard_binding
from .dragon import binding as dragon_binding
from .solid import binding as solid_binding
from .text import binding as text_binding, lower_text_scene_artifact
from ..text_scene_artifact import TextSceneArtifact

__all__ = [
    "checkerboard_binding",
    "dragon_binding",
    "solid_binding",
    "text_binding",
    "TextSceneArtifact",
    "lower_text_scene_artifact",
]
