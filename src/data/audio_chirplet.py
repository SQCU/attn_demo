"""Public functional surface of the adaptive audio chirplet basis."""

from .audio_chirplet_analysis import analyze_audio_chirplets
from .audio_chirplet_policy import select_audio_chirplet_policy
from .audio_chirplet_program import (
    audio_chirplet_decoder_packet_from_metadata,
    audio_chirplet_documents_from_decoded_metadata,
    prepare_audio_chirplet_model_packets,
)
from .audio_chirplet_synthesis import synthesize_audio_chirplets
from .audio_chirplet_types import (
    AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG,
    AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG,
    AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG,
    AudioChirpletConfig,
    AudioChirpletPolicy,
    PackedAudioChirpletDocuments,
)


__all__ = [
    "AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG",
    "AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG",
    "AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG",
    "AudioChirpletConfig",
    "AudioChirpletPolicy",
    "PackedAudioChirpletDocuments",
    "analyze_audio_chirplets",
    "audio_chirplet_decoder_packet_from_metadata",
    "audio_chirplet_documents_from_decoded_metadata",
    "prepare_audio_chirplet_model_packets",
    "select_audio_chirplet_policy",
    "synthesize_audio_chirplets",
]
