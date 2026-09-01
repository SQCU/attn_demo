"""Secondary waveform and mel relations after named chirplet synthesis."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .audio_chirplet_synthesis import PackedAudioChirpletSynthesis
from .audio_media import PackedAudioClips
from .sampled_fields import (
    SampledFieldDocumentErrorEnergy,
    sampled_field_domains_equal,
    sampled_field_document_error_energy,
)
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    packed_task_metric_coordinate_rows,
)


AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL = (
    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2"
)

_AUDIO_WAVEFORM_DOCUMENT_METRIC_NAMES = (
    "error_after_source_assigned_chirplet_canonical_dual_mse_v2",
    (
        "source_assigned_chirplet_canonical_dual_target_"
        "amplitude_power_v2"
    ),
    (
        "error_after_source_assigned_chirplet_canonical_dual_"
        "normalized_mse_v2"
    ),
    "error_after_source_assigned_chirplet_canonical_dual_snr_db_v2",
    "log_mel_spectrogram_mse",
    "mel_spectral_convergence",
    "mel_energy_symmetric_kl",
)

_AUDIO_MEL_TIME_METRIC_NAMES = (
    "log_mel_spectrogram_mse",
    "mel_energy_symmetric_kl",
)


class AudioMelRelationConfig(NamedTuple):
    transform: str
    window: str
    n_fft: int
    window_length: int
    hop_length: int
    mel_bin_count: int
    minimum_hz: float
    maximum_hz: float
    power: float
    log_floor: float
    distribution_floor: float


def audio_mel_relation_config_from_mapping(
    values: Mapping[str, object],
) -> AudioMelRelationConfig:
    """Resolve the exact declared mel-relation configuration."""

    match values:
        case {
            "transform": "log_mel_spectrogram_v1" as transform,
            "window": "hann_periodic_v1" as window,
            "n_fft": int() as n_fft,
            "window_length": int() as window_length,
            "hop_length": int() as hop_length,
            "mel_bin_count": int() as mel_bin_count,
            "minimum_hz": (int() | float()) as minimum_hz,
            "maximum_hz": (int() | float()) as maximum_hz,
            "power": (int() | float()) as power,
            "log_floor": (int() | float()) as log_floor,
            "distribution_floor": (int() | float()) as distribution_floor,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return AudioMelRelationConfig(
                        transform=transform,
                        window=window,
                        n_fft=int(n_fft),
                        window_length=int(window_length),
                        hop_length=int(hop_length),
                        mel_bin_count=int(mel_bin_count),
                        minimum_hz=float(minimum_hz),
                        maximum_hz=float(maximum_hz),
                        power=float(power),
                        log_floor=float(log_floor),
                        distribution_floor=float(distribution_floor),
                    )
                case unsupported:
                    raise TypeError(
                        "unsupported audio mel relation operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                "unsupported audio mel relation configuration "
                f"{unsupported!r}"
            )


def _mel_filterbank(
    config: AudioMelRelationConfig,
    sample_rate: int,
    device: torch.device,
) -> torch.Tensor:
    frequencies = torch.fft.rfftfreq(
        config.n_fft,
        d=1.0 / sample_rate,
        device=device,
    )
    minimum_mel = 2595.0 * torch.log10(
        frequencies.new_tensor(1.0 + config.minimum_hz / 700.0)
    )
    maximum_mel = 2595.0 * torch.log10(
        frequencies.new_tensor(1.0 + config.maximum_hz / 700.0)
    )
    mel_points = torch.linspace(
        minimum_mel,
        maximum_mel,
        config.mel_bin_count + 2,
        device=device,
    )
    hz_points = 700.0 * (torch.pow(10.0, mel_points / 2595.0) - 1.0)
    left = hz_points[:-2, None]
    center = hz_points[1:-1, None]
    right = hz_points[2:, None]
    rising = (frequencies[None, :] - left) / (center - left)
    falling = (right - frequencies[None, :]) / (right - center)
    triangular = torch.minimum(rising, falling).clamp(0.0, 1.0)
    return triangular * (2.0 / (right - left))


def _mel_spectrogram(
    values: torch.Tensor,
    config: AudioMelRelationConfig,
    sample_rate: int,
) -> torch.Tensor:
    match config.window:
        case "hann_periodic_v1":
            window = torch.hann_window(
                config.window_length,
                periodic=True,
                dtype=torch.float32,
                device=values.device,
            )
    match config.transform:
        case "log_mel_spectrogram_v1":
            spectrum = torch.stft(
                values.transpose(0, 1).to(torch.float32),
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                win_length=config.window_length,
                window=window,
                center=False,
                return_complex=True,
            ).abs().pow(config.power)
            return torch.einsum(
                "mf,cft->cmt",
                _mel_filterbank(config, sample_rate, values.device),
                spectrum,
            )


def _audio_waveform_metric_relation(
    target: PackedAudioClips,
    document_columns: torch.Tensor,
    time_sample_ids: torch.Tensor,
    time_nanoseconds: torch.Tensor,
    time_columns: torch.Tensor,
) -> TaskMetricRelation:
    """Construct the one retained audio secondary-metric schema."""

    return TaskMetricRelation(
        basis_name=AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    target.sample_ids[:, None]
                ),
                metric_names=_AUDIO_WAVEFORM_DOCUMENT_METRIC_NAMES,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="secondary_mel_time",
                axis_names=(
                    "source_identity",
                    "mel_frame_start_nanoseconds",
                ),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    torch.stack(
                        (
                            time_sample_ids,
                            time_nanoseconds,
                        ),
                        dim=1,
                    )
                ),
                metric_names=_AUDIO_MEL_TIME_METRIC_NAMES,
                metric_columns=time_columns,
            ),
        ),
    )


def measure_audio_waveform_synthesis_relation(
    target: PackedAudioClips,
    reconstruction: PackedAudioChirpletSynthesis,
    mel: AudioMelRelationConfig,
) -> tuple[TaskMetricRelation, PackedAudioChirpletSynthesis | None]:
    """Measure and retain one exact audio source-form coordinate join."""

    target_samples = target.samples
    reconstructed_samples = reconstruction.samples
    match sampled_field_domains_equal(
        target_samples.geometry,
        reconstructed_samples.geometry,
    ) and torch.equal(
        reconstruction.sample_rates,
        torch.full_like(reconstruction.sample_rates, target.sample_rate),
    ):
        case False:
            document_count = target.sample_ids.shape[0]
            return (
                _audio_waveform_metric_relation(
                    target,
                    target_samples.values.new_full(
                        (
                            document_count,
                            len(_AUDIO_WAVEFORM_DOCUMENT_METRIC_NAMES),
                        ),
                        torch.nan,
                        dtype=torch.float64,
                    ),
                    target.sample_ids.new_empty(0),
                    target.sample_ids.new_empty(0),
                    target_samples.values.new_empty(
                        (0, len(_AUDIO_MEL_TIME_METRIC_NAMES)),
                        dtype=torch.float32,
                    ),
                ),
                None,
            )
        case True:
            pass

    match sampled_field_document_error_energy(
        target_samples,
        reconstructed_samples,
    ):
        case SampledFieldDocumentErrorEnergy(
            squared_error=squared_error,
            target_energy=target_energy,
            scalar_counts=scalar_counts,
        ):
            pass
    mean_denominator = scalar_counts.to(torch.float64).clamp_min(1.0)
    mse = squared_error / mean_denominator
    power = target_energy / mean_denominator
    amplitude_tiny = torch.finfo(target_samples.values.dtype).tiny
    normalized = mse / power.clamp_min(amplitude_tiny)
    amplitude_columns = torch.stack(
        (
            mse,
            power,
            normalized,
            -10.0 * torch.log10(normalized.clamp_min(amplitude_tiny)),
        ),
        dim=1,
    )

    mel_document_columns = []
    time_sample_ids = []
    time_nanoseconds = []
    time_columns = []
    document_count = target_samples.geometry.domain_extents.shape[0]
    for document in range(document_count):
        begin = int(target_samples.geometry.document_offsets[document])
        end = int(target_samples.geometry.document_offsets[document + 1])
        channel_count = int(
            target_samples.geometry.runtime_scalar_counts[document]
        )
        target_values = target_samples.values[begin:end, :channel_count]
        reconstruction_values = reconstructed_samples.values[
            begin:end,
            :channel_count,
        ]
        match end - begin >= mel.n_fft and channel_count > 0:
            case False:
                mel_document_columns.append(
                    target_samples.values.new_full(
                        (3,),
                        torch.nan,
                        dtype=torch.float32,
                    )
                )
                continue
            case True:
                pass
        target_mel = _mel_spectrogram(
            target_values,
            mel,
            target.sample_rate,
        )
        reconstruction_mel = _mel_spectrogram(
            reconstruction_values,
            mel,
            target.sample_rate,
        )
        target_log = torch.log(target_mel.clamp_min(mel.log_floor))
        reconstruction_log = torch.log(
            reconstruction_mel.clamp_min(mel.log_floor)
        )
        frame_mse = (target_log - reconstruction_log).square().mean((0, 1))
        target_distribution = target_mel / target_mel.sum(
            1,
            keepdim=True,
        ).clamp_min(mel.distribution_floor)
        reconstruction_distribution = reconstruction_mel / (
            reconstruction_mel.sum(1, keepdim=True).clamp_min(
                mel.distribution_floor
            )
        )
        target_safe = target_distribution.clamp_min(mel.distribution_floor)
        reconstruction_safe = reconstruction_distribution.clamp_min(
            mel.distribution_floor
        )
        frame_kl = 0.5 * (
            (
                target_safe
                * (torch.log(target_safe) - torch.log(reconstruction_safe))
            ).sum(1)
            + (
                reconstruction_safe
                * (torch.log(reconstruction_safe) - torch.log(target_safe))
            ).sum(1)
        ).mean(0)
        mel_document_columns.append(
            torch.stack(
                (
                    frame_mse.mean(),
                    torch.linalg.vector_norm(reconstruction_mel - target_mel)
                    / torch.linalg.vector_norm(target_mel).clamp_min(
                        mel.log_floor
                    ),
                    frame_kl.mean(),
                )
            )
        )
        frame_count = frame_mse.shape[0]
        time_sample_ids.append(target.sample_ids[document].expand(frame_count))
        time_nanoseconds.append(
            torch.div(
                torch.arange(
                    frame_count,
                    dtype=torch.int64,
                    device=target_samples.values.device,
                )
                * mel.hop_length
                * 1_000_000_000
                + target.sample_rate // 2,
                target.sample_rate,
                rounding_mode="floor",
            )
        )
        time_columns.append(torch.stack((frame_mse, frame_kl), dim=1))
    match tuple(mel_document_columns):
        case ():
            retained_mel_document_columns = target_samples.values.new_empty(
                (0, 3),
                dtype=torch.float32,
            )
        case mel_columns:
            retained_mel_document_columns = torch.stack(mel_columns)
    match tuple(time_columns):
        case ():
            retained_time_sample_ids = target.sample_ids.new_empty(0)
            retained_time_nanoseconds = target.sample_ids.new_empty(0)
            retained_time_columns = target_samples.values.new_empty(
                (0, len(_AUDIO_MEL_TIME_METRIC_NAMES)),
                dtype=torch.float32,
            )
        case _:
            retained_time_sample_ids = torch.cat(time_sample_ids)
            retained_time_nanoseconds = torch.cat(time_nanoseconds)
            retained_time_columns = torch.cat(time_columns)
    return (
        _audio_waveform_metric_relation(
            target,
            torch.cat(
                (amplitude_columns, retained_mel_document_columns),
                dim=1,
            ),
            retained_time_sample_ids,
            retained_time_nanoseconds,
            retained_time_columns,
        ),
        reconstruction,
    )


__all__ = [
    "AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL",
    "AudioMelRelationConfig",
    "audio_mel_relation_config_from_mapping",
    "measure_audio_waveform_synthesis_relation",
]
