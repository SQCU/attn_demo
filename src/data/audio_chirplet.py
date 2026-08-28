"""Public functional surface of the source-assigned audio chirplet frame."""

from .audio_chirplet_analysis import analyze_audio_chirplets
from .audio_chirplet_frame import complete_audio_chirplet_frame_roundtrip
from .audio_chirplet_synthesis import (
    PackedAudioChirpletSynthesis,
    synthesize_audio_chirplets,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    BasisRejectionPolicy,
    PackedAudioChirpletDocuments,
    audio_chirplet_config_from_mapping,
)


__all__ = [
    "AudioChirpletConfig",
    "BasisRejectionPolicy",
    "PackedAudioChirpletSynthesis",
    "PackedAudioChirpletDocuments",
    "analyze_audio_chirplets",
    "audio_chirplet_config_from_mapping",
    "complete_audio_chirplet_frame_roundtrip",
    "synthesize_audio_chirplets",
]
