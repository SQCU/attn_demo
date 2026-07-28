from types import SimpleNamespace

import torch

from codec.rectangular_field import field_to_raster, raster_to_field
from codec.token_autoencoder import TokenAutoencoderCodec


def _spec():
    return SimpleNamespace(
        codebook=SimpleNamespace(
            entries=8,
            dim=4,
            stages=2,
            tokens=5,
        ),
        width=SimpleNamespace(
            model=32,
            heads=4,
            ff=64,
        ),
        depth=SimpleNamespace(
            encoder=1,
            decoder=1,
        ),
        experiment=SimpleNamespace(
            channels=3,
            encoder_latent_depth=1,
            decoder_output_depth=1,
            field_basis_heads=1,
            field_basis_model=32,
            tokenizer_beam_width=2,
            learnable_token_factor_transforms=True,
        ),
        norm=SimpleNamespace(eps=1e-6),
        init=SimpleNamespace(std=0.05),
    )


def _routed_spec():
    spec = _spec()
    spec.codebook = SimpleNamespace(
        kind="routed_nvfp4",
        active=2,
        level_scale=0.5,
        dim=6,
        tokens=5,
    )
    spec.experiment.field_basis_heads = 2
    spec.experiment.tokenizer_router_temperature = 0.2
    spec.experiment.tokenizer_straight_through_temperature = 0.25
    return spec


def test_token_ae_parameters_do_not_depend_on_resolution_or_aspect_ratio():
    model = TokenAutoencoderCodec(
        _spec(),
        torch.tensor([-1.0, 1.0]),
    )
    model.eval()
    parameter_shapes = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
    }

    for height, width in ((8, 32), (32, 8), (13, 19), (17, 17)):
        raster = torch.rand(2, 3, height, width)
        field, layout = raster_to_field(raster)
        encoding = model.encode(field, layout, budget=3)
        decoded_field = model.decode_ids(encoding.ids, layout)
        decoded_raster = field_to_raster(decoded_field, layout)

        assert encoding.ids.shape == (2, 3)
        assert decoded_field.shape == (2, height * width, 3)
        assert decoded_raster.shape == raster.shape
        assert {
            name: tuple(parameter.shape)
            for name, parameter in model.named_parameters()
        } == parameter_shapes


def test_rectangular_field_permutation_round_trips_exactly():
    for height, width in ((3, 11), (11, 3), (7, 9)):
        raster = torch.arange(
            2 * 3 * height * width,
            dtype=torch.float32,
        ).reshape(2, 3, height, width)
        field, layout = raster_to_field(raster)
        assert torch.equal(field_to_raster(field, layout), raster)


def test_tied_rectangular_analysis_and_synthesis_are_exact_adjoints():
    model = TokenAutoencoderCodec(
        _spec(),
        torch.tensor([-1.0, 1.0]),
    )
    model.eval()
    raster = torch.rand(2, 3, 13, 19)
    field, layout = raster_to_field(raster)
    vectors = torch.randn(2, 4, 4)
    analyzed = model.analysis.basis.analysis(field, layout, budget=4)
    synthesized = model.synthesis.basis.synthesis(vectors, layout)
    left = (analyzed * vectors).sum()
    right = ((field - 0.5) * (synthesized - 0.5)).sum()

    assert torch.allclose(left, right, atol=2e-5, rtol=2e-5)


def test_routed_four_bit_codec_uses_one_scalar_token_on_every_rectangle():
    model = TokenAutoencoderCodec(
        _routed_spec(),
        torch.empty(0),
    )
    model.eval()
    parameter_shapes = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
    }
    for height, width in ((8, 32), (32, 8), (13, 19), (17, 17)):
        raster = torch.rand(2, 3, height, width)
        field, layout = raster_to_field(raster)
        encoding = model.encode(field, layout, budget=5)
        reconstruction = model.decode_ids(encoding.ids, layout)

        assert encoding.ids.shape == (2, 5)
        assert encoding.ids.dtype == torch.int64
        assert reconstruction.shape == field.shape
        assert torch.allclose(
            encoding.quantized,
            model.quantizer.synthesis(encoding.ids),
            atol=1e-6,
        )
        assert {
            name: tuple(parameter.shape)
            for name, parameter in model.named_parameters()
        } == parameter_shapes
