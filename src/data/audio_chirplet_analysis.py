"""Complete complex chirplet-frame analysis over ragged audio documents."""

from __future__ import annotations

import math

import torch

from .audio_chirplet_types import (
    AudioChirpletConfig,
    PackedAudioChirpletDocuments,
)
from .basis_rows import BasisRejectionPolicy, PackedBasisRefinementGraph
from .audio_media import PackedAudioClips
from .basis_refinement_graph import (
    child_logit_tail_selection,
    morton_prefix_codes,
    realized_refinement_graph,
    signed_frequency_ordinals,
)
from .basis_rows import PackedBasisRows
from .source_sampling import exclusive_prefix_offsets


def _window_values(
    length: int,
    law: str,
    *,
    device: torch.device,
) -> torch.Tensor:
    match law:
        case "rectangular_v1":
            return torch.ones(length, dtype=torch.float32, device=device)
        case "sqrt_hann_periodic_v1":
            return torch.hann_window(
                length,
                periodic=True,
                dtype=torch.float32,
                device=device,
            ).sqrt()


def _packed_windows(
    clips: PackedAudioClips,
    *,
    length: int,
    hop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sample_counts = clips.document_offsets.diff()
    window_counts = torch.div(
        sample_counts + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_offsets = exclusive_prefix_offsets(window_counts)
    documents = torch.repeat_interleave(
        torch.arange(
            sample_counts.shape[0],
            dtype=torch.int64,
            device=clips.values.device,
        ),
        window_counts,
    )
    ordinals = (
        torch.arange(window_offsets[-1], device=clips.values.device)
        - window_offsets[documents]
    )
    local_samples = (
        ordinals[:, None] * hop
        + torch.arange(length, device=clips.values.device)[None, :]
    )
    live = local_samples < sample_counts[documents, None]
    source_positions = (
        clips.document_offsets[documents, None]
        + local_samples.clamp_max(sample_counts[documents, None] - 1)
    )
    gathered = clips.values.index_select(0, source_positions.reshape(-1)).view(
        documents.shape[0],
        length,
        clips.values.shape[1],
    )
    return (
        torch.where(live[..., None], gathered, torch.zeros_like(gathered)),
        documents,
        ordinals,
        window_counts,
    )


def _chirp_demodulation(
    length: int,
    chirp_rate_hz_per_second: float,
    sample_rate: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    seconds = (
        torch.arange(length, dtype=torch.float32, device=device)
        - 0.5 * (length - 1)
    ) / sample_rate
    phase = -2.0 * math.pi * 0.5 * chirp_rate_hz_per_second * seconds.square()
    return torch.polar(torch.ones_like(phase), phase)


def _signed_frequencies(length: int, *, device: torch.device) -> torch.Tensor:
    return torch.fft.fftfreq(length, d=1.0 / length, device=device).to(torch.int64)


def _integer_width(maximum: torch.Tensor) -> torch.Tensor:
    positive = maximum > 0
    return torch.where(
        positive,
        torch.floor(torch.log2(maximum.clamp_min(1).to(torch.float32))).to(
            torch.int64
        )
        + 1,
        torch.zeros_like(maximum),
    )


def _morton_axis_bit_widths(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> torch.Tensor:
    sample_counts = clips.document_offsets.diff()
    maximum_windows = torch.stack(
        tuple(
            torch.div(sample_counts + hop - 1, hop, rounding_mode="floor")
            for hop in config.hop_lengths
        ),
        dim=1,
    ).amax(1)
    document_count = sample_counts.shape[0]
    return torch.stack(
        (
            torch.full(
                (document_count,),
                max(len(config.window_lengths) - 1, 0).bit_length(),
                dtype=torch.int64,
                device=clips.values.device,
            ),
            _integer_width(maximum_windows - 1),
            torch.full(
                (document_count,),
                max(max(config.window_lengths) - 1, 0).bit_length(),
                dtype=torch.int64,
                device=clips.values.device,
            ),
            torch.full(
                (document_count,),
                max(len(config.chirp_rates_hz_per_second) - 1, 0).bit_length(),
                dtype=torch.int64,
                device=clips.values.device,
            ),
        ),
        dim=1,
    )


def _complete_frame_statistics(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    document_count = clips.document_offsets.shape[0] - 1
    energy = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=clips.values.device,
    )
    counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=clips.values.device,
    )
    rate_count = len(config.chirp_rates_hz_per_second)
    for length, hop in zip(config.window_lengths, config.hop_lengths):
        windows, documents, _, window_counts = _packed_windows(
            clips,
            length=length,
            hop=hop,
        )
        window = _window_values(length, config.window_law, device=clips.values.device)
        window_energy = (windows * window[None, :, None]).square().sum((1, 2))
        energy.index_add_(0, documents, window_energy * rate_count)
        counts += window_counts * length * rate_count
    return counts, energy


def _analyzed_rows(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    policy: BasisRejectionPolicy,
    coefficient_rms: torch.Tensor,
    axis_bit_widths: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    PackedBasisRefinementGraph,
    PackedBasisRefinementGraph,
]:
    selected_values = []
    selected_addresses = []
    selected_documents = []
    selected_codes = []
    selected_epsilon = []
    intrinsic_documents = []
    intrinsic_codes = []
    intrinsic_depths = []
    intrinsic_epsilon = []
    log_threshold = math.log(policy.critical_epsilon)
    log_intrinsic_minimum = math.log(
        policy.intrinsic_critical_epsilon_minimum
    )
    for scale_index, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        windows, window_documents, window_ordinals, _ = _packed_windows(
            clips,
            length=length,
            hop=hop,
        )
        window = _window_values(length, config.window_law, device=clips.values.device)
        frequencies = _signed_frequencies(length, device=clips.values.device)
        for rate_index, chirp_rate in enumerate(
            config.chirp_rates_hz_per_second
        ):
            demodulation = _chirp_demodulation(
                length,
                chirp_rate,
                clips.sample_rate,
                device=clips.values.device,
            )
            coefficients = torch.fft.fft(
                windows.to(torch.complex64)
                * window[None, :, None]
                * demodulation[None, :, None],
                dim=1,
                norm="ortho",
            )
            documents = window_documents[:, None].expand(
                -1, length
            ).reshape(-1)
            addresses = torch.stack(
                (
                    torch.full_like(documents, scale_index),
                    window_ordinals[:, None].expand(-1, length).reshape(-1),
                    frequencies[None, :].expand(
                        window_documents.shape[0], -1
                    ).reshape(-1),
                    torch.full_like(documents, rate_index),
                ),
                dim=1,
            )
            morton_coordinates = addresses.clone()
            morton_coordinates[:, 2] = signed_frequency_ordinals(addresses[:, 2])
            codes, depths = morton_prefix_codes(
                morton_coordinates,
                axis_bit_widths.index_select(0, documents),
            )
            flat = coefficients.reshape(-1, coefficients.shape[2])
            norm = flat.abs().square().sum(1).sqrt()
            log_epsilon = torch.log(
                norm / coefficient_rms.index_select(0, documents)
            )
            intrinsic = log_epsilon >= log_intrinsic_minimum
            intrinsic_documents.append(documents[intrinsic])
            intrinsic_codes.append(codes[intrinsic])
            intrinsic_depths.append(depths[intrinsic])
            intrinsic_epsilon.append(log_epsilon[intrinsic])
            threshold_positions = torch.nonzero(
                log_epsilon >= log_threshold
            ).flatten()
            keep = torch.zeros_like(log_epsilon, dtype=torch.bool)
            keep[threshold_positions] = child_logit_tail_selection(
                documents.index_select(0, threshold_positions),
                codes.index_select(0, threshold_positions),
                depths.index_select(0, threshold_positions),
                log_epsilon.index_select(0, threshold_positions),
                policy.child_logit_tail_mass,
            )
            selected_values.append(flat[keep])
            selected_addresses.append(addresses[keep])
            selected_documents.append(documents[keep])
            selected_codes.append(codes[keep])
            selected_epsilon.append(log_epsilon[keep])
    values = torch.cat(selected_values)
    addresses = torch.cat(selected_addresses)
    documents = torch.cat(selected_documents)
    codes = torch.cat(selected_codes)
    epsilon = torch.cat(selected_epsilon)
    order = torch.argsort(codes, stable=True)
    order = order[torch.argsort(documents[order], stable=True)]
    document_count = clips.document_offsets.shape[0] - 1
    intrinsic_documents_tensor = torch.cat(intrinsic_documents)
    intrinsic_codes_tensor = torch.cat(intrinsic_codes)
    intrinsic_depths_tensor = torch.cat(intrinsic_depths)
    intrinsic_epsilon_tensor = torch.cat(intrinsic_epsilon)
    realized_depths = axis_bit_widths.sum(1).index_select(0, documents)
    return (
        values[order],
        addresses[order],
        documents[order],
        codes[order],
        epsilon[order],
        realized_refinement_graph(
            document_ids=intrinsic_documents_tensor,
            leaf_codes=intrinsic_codes_tensor,
            leaf_depths=intrinsic_depths_tensor,
            leaf_log_epsilon=intrinsic_epsilon_tensor,
            document_count=document_count,
        ),
        realized_refinement_graph(
            document_ids=documents[order],
            leaf_codes=codes[order],
            leaf_depths=realized_depths[order],
            leaf_log_epsilon=epsilon[order],
            document_count=document_count,
        ),
    )


def audio_chirplet_values_at_coordinates(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate only requested atoms for exact full-reference measurement."""

    values = torch.zeros(
        addresses.shape[0],
        clips.values.shape[1],
        dtype=torch.complex64,
        device=clips.values.device,
    )
    sample_counts = clips.document_offsets.diff()
    for scale, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        for rate, chirp_rate in enumerate(config.chirp_rates_hz_per_second):
            selected = torch.nonzero(
                addresses[:, 0].eq(scale) & addresses[:, 3].eq(rate)
            ).flatten()
            match selected.shape[0]:
                case 0:
                    continue
                case _:
                    pass
            selected_documents = document_ids.index_select(0, selected)
            local_samples = (
                addresses.index_select(0, selected)[:, 1, None] * hop
                + torch.arange(length, device=clips.values.device)[None, :]
            )
            live = local_samples < sample_counts.index_select(
                0,
                selected_documents,
            )[:, None]
            source_positions = (
                clips.document_offsets.index_select(0, selected_documents)[:, None]
                + local_samples.clamp_max(
                    sample_counts.index_select(0, selected_documents)[:, None] - 1
                )
            )
            windows = clips.values.index_select(
                0,
                source_positions.reshape(-1),
            ).view(selected.shape[0], length, clips.values.shape[1])
            windows = torch.where(
                live[..., None],
                windows,
                torch.zeros_like(windows),
            )
            window = _window_values(
                length,
                config.window_law,
                device=clips.values.device,
            )
            demodulation = _chirp_demodulation(
                length,
                chirp_rate,
                clips.sample_rate,
                device=clips.values.device,
            )
            coefficients = torch.fft.fft(
                windows.to(torch.complex64)
                * window[None, :, None]
                * demodulation[None, :, None],
                dim=1,
                norm="ortho",
            )
            frequencies = torch.remainder(
                addresses.index_select(0, selected)[:, 2],
                length,
            )
            values.index_copy_(
                0,
                selected,
                coefficients[
                    torch.arange(selected.shape[0], device=values.device),
                    frequencies,
                ],
            )
    return torch.view_as_real(values).reshape(
        values.shape[0],
        values.shape[1] * 2,
    )


def analyze_audio_chirplets(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    policy: BasisRejectionPolicy,
) -> PackedAudioChirpletDocuments:
    """Analyze every configured scale, chirp rate, and DFT frequency."""

    complete_counts, complete_energy = _complete_frame_statistics(clips, config)
    coefficient_rms = torch.sqrt(
        complete_energy / complete_counts.to(torch.float32)
    ).clamp_min(torch.finfo(torch.float32).tiny)
    axis_bit_widths = _morton_axis_bit_widths(clips, config)
    (
        complex_values,
        addresses,
        document_ids,
        codes,
        _log_epsilon,
        intrinsic_graph,
        realized_graph,
    ) = _analyzed_rows(clips, config, policy, coefficient_rms, axis_bit_widths)
    scalar_values = torch.view_as_real(complex_values).reshape(
        complex_values.shape[0], clips.values.shape[1] * 2
    )
    document_count = clips.document_offsets.shape[0] - 1
    retained_energy = torch.zeros_like(complete_energy).index_add(
        0,
        document_ids,
        complex_values.abs().square().sum(1),
    )
    leaf_depths = axis_bit_widths.sum(1).index_select(0, document_ids)
    return PackedAudioChirpletDocuments(
        rows=PackedBasisRows(
            values=scalar_values,
            addresses=addresses,
            morton_codes=codes,
            morton_depths=leaf_depths,
            valid_counts=clips.channel_counts.index_select(0, document_ids) * 2,
            document_ids=document_ids,
            document_offsets=exclusive_prefix_offsets(
                torch.bincount(document_ids, minlength=document_count)
            ),
        ),
        intrinsic_graph=intrinsic_graph,
        realized_graph=realized_graph,
        sample_counts=clips.document_offsets.diff(),
        channel_counts=clips.channel_counts,
        channel_capacity=clips.values.shape[1],
        sample_rate=clips.sample_rate,
        window_lengths=config.window_lengths,
        hop_lengths=config.hop_lengths,
        chirp_rates_hz_per_second=config.chirp_rates_hz_per_second,
        morton_axis_bit_widths=axis_bit_widths,
        complete_coefficient_counts=complete_counts,
        complete_coefficient_energy=complete_energy,
        retained_coefficient_energy=retained_energy,
        coefficient_rms=coefficient_rms,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )


__all__ = [
    "analyze_audio_chirplets",
    "audio_chirplet_values_at_coordinates",
]
