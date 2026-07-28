import unittest
from types import SimpleNamespace

import torch

from codec.codex_experiment import CodexIIICodec
from codec.decoder_codex_iii import Decoder
from codec.encoder_codex_iii import (
    Encoder,
    validate_morton_ordinals,
)
from codec.intercode_iv import IntercodeIV, PackedDeltaReadout
from codec.token_vocabulary import SparseFactorizedVocabulary
from codec.tokenizer import FactorizedNearestTokenizer
from codec.vocab_codex_iii import CodexIIITokenizer, CodexIIIVocabulary


def _spec():
    return SimpleNamespace(
        codebook=SimpleNamespace(
            dim=4,
            tokens=64,
            max_components=3,
            maximum_amplitude=2.0,
        ),
        width=SimpleNamespace(
            model=8,
            brick=8,
            heads=2,
            head=4,
            ff=16,
        ),
        depth=SimpleNamespace(
            encoder=1,
            decoder=1,
        ),
        experiment=SimpleNamespace(
            reversible_gate_initialization=0.05,
        ),
        norm=SimpleNamespace(eps=1e-6),
        init=SimpleNamespace(std=0.05),
    )


class CodexIIIVocabularyTests(unittest.TestCase):
    def test_old_four_token_tuple_is_one_sliced_row_without_information_loss(self):
        vocabulary = SparseFactorizedVocabulary(
            dimension=3,
            component_entries=6,
            components=4,
            amplitudes=torch.tensor([-1.0, 1.0]),
            trainable_amplitudes=False,
        )
        coordinates = torch.tensor(
            [
                [0, 3, 4, 1],
                [5, 2, 1, 4],
            ]
        )
        ids = vocabulary.row_ids(coordinates)
        slices = vocabulary.embedding_slices(ids)
        readout = PackedDeltaReadout(dimension=3, components=4)

        self.assertEqual(ids.shape, (2,))
        self.assertEqual(slices.shape, (2, 4, 3))
        self.assertTrue(
            torch.equal(
                readout(slices),
                vocabulary.embedding(ids),
            )
        )

        tokenizer = FactorizedNearestTokenizer(vocabulary)
        vectors = torch.randn(5, 3, requires_grad=True)
        tokenization = tokenizer(vectors)
        loss = readout(tokenization.passthrough_slices).square().mean()
        loss.backward()
        for gradient in (
            vectors.grad,
            vocabulary.transforms.grad,
            readout.maps.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.norm()), 0.0)

    def test_one_scalar_id_names_one_factorized_vq_row(self):
        vocabulary = CodexIIIVocabulary(
            dimension=3,
            max_components=2,
            amplitudes=torch.tensor([-1.0, 1.0]),
            trainable_amplitudes=False,
        )
        coordinates = torch.tensor(
            [
                [0, 0],
                [0, 1],
                [4, 0],
                [3, 6],
            ],
            dtype=torch.int64,
        )
        ids = vocabulary.row_ids(coordinates)
        tables = vocabulary.component_tables()
        expected = (
            tables[0].index_select(0, coordinates[:, 0])
            + tables[1].index_select(0, coordinates[:, 1])
        )
        slices = vocabulary.embedding_slices(ids)

        self.assertEqual(ids.shape, (4,))
        self.assertEqual(ids.dtype, torch.int64)
        self.assertTrue(torch.equal(vocabulary.row_components(ids), coordinates))
        self.assertEqual(slices.shape, (4, 2, 3))
        self.assertTrue(torch.allclose(slices.sum(dim=-2), expected, atol=1e-6))
        self.assertTrue(torch.equal(vocabulary.embedding(ids), expected))

    def test_identity_initialization_contains_the_old_additive_rows_exactly(self):
        dimension = 3
        components = 4
        amplitudes = torch.tensor([-2.0, -1.0, 1.0, 2.0])
        vocabulary = CodexIIIVocabulary(
            dimension=dimension,
            max_components=components,
            amplitudes=amplitudes,
            trainable_amplitudes=False,
        )
        old_coordinates = torch.tensor(
            [
                [0, 4, 8, 11],
                [3, 7, 1, 9],
            ],
            dtype=torch.int64,
        )
        # Codex III reserves slot row zero for inactivity.  Adding one embeds
        # every old mandatory-component row into the new variable-support E.
        ids = vocabulary.row_ids(old_coordinates + 1)
        axes = torch.eye(dimension)
        old_table = (
            axes[:, None, :] * amplitudes[None, :, None]
        ).reshape(dimension * amplitudes.numel(), dimension)
        expected = torch.stack(
            [
                old_table.index_select(0, row).sum(dim=0)
                for row in old_coordinates
            ]
        )

        self.assertTrue(
            torch.allclose(vocabulary.embedding(ids), expected, atol=1e-6)
        )

    def test_support_is_variable_instead_of_fixed_top_k(self):
        vocabulary = CodexIIIVocabulary(
            dimension=3,
            max_components=3,
            amplitudes=torch.tensor([-1.0, 1.0]),
            trainable_amplitudes=False,
        )
        coordinates = torch.tensor(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 2, 0],
                [1, 2, 3],
            ],
            dtype=torch.int64,
        )
        ids = vocabulary.row_ids(coordinates)

        self.assertTrue(
            torch.equal(
                vocabulary.active_components(ids),
                torch.tensor([0, 1, 2, 3]),
            )
        )

        tokenizer = CodexIIITokenizer(vocabulary)
        tokenizer.eval()
        result = tokenizer(
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ]
            )
        )
        self.assertEqual(result.ids.shape, (2,))
        self.assertEqual(int(result.active_components[0]), 0)
        self.assertEqual(int(result.active_components[1]), 1)
        self.assertTrue(
            torch.allclose(
                result.quantized,
                vocabulary.embedding(result.ids),
                atol=1e-6,
            )
        )

    def test_router_ste_reaches_input_policy_and_finite_vocabulary(self):
        torch.manual_seed(4)
        vocabulary = CodexIIIVocabulary(
            dimension=4,
            max_components=3,
            amplitudes=torch.tensor([-1.0, -0.5, 0.5, 1.0]),
            maximum_amplitude=1.5,
        )
        tokenizer = CodexIIITokenizer(
            vocabulary,
            temperature=0.4,
            router_strength=0.5,
        )
        vectors = torch.randn(2, 5, 4, requires_grad=True)
        target = torch.randn_like(vectors)
        result = tokenizer(vectors)
        loss = (
            (result.passthrough - target).square().mean()
            + 0.25 * result.commitment_residual.square().mean()
            + 0.25 * result.codebook_residual.square().mean()
        )
        loss.backward()

        for gradient in (
            vectors.grad,
            tokenizer.router_weight.grad,
            tokenizer.router_bias.grad,
            vocabulary.frames.grad,
            vocabulary.amplitude_parameters.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.norm()), 0.0)

    def test_finite_alphabet_bounds_code_vectors_for_unbounded_inputs(self):
        vocabulary = CodexIIIVocabulary(
            dimension=5,
            max_components=4,
            amplitudes=torch.tensor([-1.0, 1.0]),
            maximum_amplitude=1.25,
        )
        tokenizer = CodexIIITokenizer(vocabulary)
        tokenizer.eval()
        result = tokenizer(torch.randn(7, 5) * 1e20)

        self.assertTrue(torch.isfinite(result.quantized).all())
        self.assertTrue(
            torch.all(
                result.quantized.norm(dim=-1)
                <= vocabulary.max_components
                * float(vocabulary.maximum_amplitude)
                + 1e-5
            )
        )


class IntercodeIVTests(unittest.TestCase):
    def test_radial_map_is_bounded_zero_preserving_and_invertible(self):
        torch.manual_seed(7)
        intercode = IntercodeIV(
            8,
            radius_knee=1.0,
            companding_scale=0.1,
            eps=1e-9,
        ).double()
        vectors = torch.randn(4, 5, 8, dtype=torch.float64)
        vectors[0, 0].zero_()
        vectors[1] *= 1e-3
        vectors[2] *= 20.0

        bounded = intercode.encode(vectors)
        pair_radius = bounded.reshape(4, 5, 4, 2).norm(dim=-1)
        reconstruction = intercode.decode(bounded, project=False)

        self.assertTrue(torch.equal(bounded[0, 0], torch.zeros(8)))
        self.assertTrue(torch.all(pair_radius < 1.0))
        self.assertTrue(
            torch.allclose(
                reconstruction,
                vectors,
                atol=2e-7,
                rtol=2e-7,
            )
        )

    def test_cartesian_quantization_stays_finite_and_trains_compander(self):
        torch.manual_seed(8)
        intercode = IntercodeIV(8)
        vectors = torch.randn(6, 8, requires_grad=True)
        bounded = intercode.encode(vectors)
        hard = torch.round(bounded * 7.0) / 7.0
        passthrough = bounded + (hard - bounded).detach()
        reconstruction = intercode.decode(passthrough)
        loss = (reconstruction - vectors.detach()).square().mean()
        loss.backward()

        self.assertTrue(torch.isfinite(reconstruction).all())
        for gradient in (
            vectors.grad,
            intercode._radius_knee.grad,
            intercode._companding_scale.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())

        projected = intercode.project(torch.full((2, 8), 1e6))
        radii = projected.reshape(2, 4, 2).norm(dim=-1)
        self.assertTrue(torch.all(radii < 1.0))
        decoded_extreme = intercode.decode(torch.full((2, 8), 1e6))
        decoded_radii = decoded_extreme.reshape(2, 4, 2).norm(dim=-1)
        self.assertTrue(
            torch.all(decoded_radii <= intercode.maximum_decoded_radius + 1e-4)
        )

    def test_packed_delta_slices_reproduce_sum_and_restore_axis_units(self):
        torch.manual_seed(10)
        intercode = IntercodeIV(
            8,
            maximum_tokens=5,
            components=3,
        )
        vectors = torch.randn(7, 5, 8)
        vectors[..., 0] *= 20.0
        vectors[..., 1] *= 0.02
        intercode.set_axis_scales_(vectors)
        bounded = intercode.encode(vectors)
        slices = bounded.new_zeros(7, 5, 3, 8)
        slices[..., 0, :] = bounded

        sliced = intercode.decode_slices(slices, project=False)
        summed = intercode.decode(slices.sum(dim=-2), project=False)

        self.assertTrue(torch.allclose(sliced, summed, atol=1e-6))
        self.assertTrue(torch.allclose(sliced, vectors, atol=2e-4, rtol=2e-4))


class CodexIIICoefficientFlowTests(unittest.TestCase):
    def test_intercode_iv_is_the_bounded_invertible_vq_boundary(self):
        torch.manual_seed(13)
        spec = _spec()
        model = CodexIIICodec(
            spec,
            2,
            torch.tensor([-1.0, -0.5, 0.5, 1.0]),
        )
        coefficients = torch.randn(2, 7, spec.width.brick)
        ordinals = torch.arange(7)

        encoding = model.encode(coefficients, ordinals, budget=9)
        pair_radii = encoding.code_vectors.reshape(2, 9, 2, 2).norm(dim=-1)
        decoded_ids = model.decode_ids(encoding.ids, ordinals)
        continuous = model.continuous_round_trip(coefficients, ordinals)

        self.assertTrue(torch.all(pair_radii < 1.0))
        self.assertEqual(encoding.ids.shape, (2, 9))
        self.assertEqual(encoding.quantized_slices.shape, (2, 9, 3, 4))
        self.assertEqual(decoded_ids.shape, coefficients.shape)
        self.assertTrue(
            torch.allclose(
                continuous,
                coefficients,
                atol=3e-5,
                rtol=3e-5,
            )
        )

        model.train()
        result = model(coefficients, ordinals, budget=9)
        loss = (
            (result.reconstruction - coefficients).square().mean()
            + model.intercode.sparse_pursuit_loss(
                result.encoding.analysis_vectors,
                active=spec.codebook.max_components,
            )
        )
        loss.backward()
        for gradient in (
            model.intercode.axis_log_scales.grad,
            model.intercode.axis_frame_parameters.grad,
            model.intercode.slice_readouts.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())

    def test_both_coefficient_interfaces_require_morton_rank_order(self):
        starts = [0, 5]
        lengths = [5, 3]
        ordinals = torch.cat((torch.arange(5), torch.arange(3)))
        validate_morton_ordinals(ordinals, starts, lengths)

        invalid = ordinals.clone()
        invalid[1], invalid[2] = invalid[2].clone(), invalid[1].clone()
        with self.assertRaises(ValueError):
            validate_morton_ordinals(invalid, starts, lengths)

        encoder = Encoder(_spec(), k=2)
        decoder = Decoder(encoder)
        token_vectors = torch.randn(2, 2, 4)
        with self.assertRaises(ValueError):
            decoder(
                token_vectors,
                torch.tensor([0, 2, 1, 3]),
            )

    def test_encoder_codes_decoder_preserves_coefficient_axis_contract(self):
        spec = _spec()
        encoder = Encoder(spec, k=2)
        vocabulary = CodexIIIVocabulary(
            dimension=spec.codebook.dim,
            max_components=3,
            amplitudes=torch.tensor([-1.0, 1.0]),
        )
        tokenizer = CodexIIITokenizer(vocabulary)
        decoder = Decoder(encoder)

        coefficients = torch.randn(2, 5, spec.width.brick)
        ordinals = torch.arange(5)
        code_count = 6
        queries = encoder(
            coefficients,
            ordinals,
            code_count=code_count,
        )
        tokenization = tokenizer(queries)
        reconstructed_coefficients = decoder(
            tokenization.passthrough,
            torch.arange(5),
        )

        # The bottleneck is one scalar ID per code vector: no residual/stage
        # axis and no assertion that a code is itself coarse or fine.
        self.assertEqual(tokenization.ids.shape, (2, code_count))
        # The decoder's n axis is coefficients' in the same increasing Morton
        # rank convention as the encoder's input coefficient axis.
        self.assertEqual(reconstructed_coefficients.shape, (2, 5, 8))

    def test_continuous_full_rate_path_is_the_exact_algebraic_inverse(self):
        torch.manual_seed(9)
        encoder = Encoder(_spec(), k=2)
        decoder = Decoder(encoder)
        coefficients = torch.randn(3, 7, 8)
        ordinals = torch.arange(7)
        vectors = encoder.all_vectors(coefficients, ordinals)
        reconstruction = decoder.from_full_vectors(vectors, ordinals)

        self.assertIs(decoder.transform, encoder.transform)
        self.assertEqual(vectors.shape, (3, 14, 4))
        self.assertTrue(
            torch.allclose(
                reconstruction,
                coefficients,
                atol=2e-5,
                rtol=2e-5,
            )
        )

    def test_decoder_parameter_shapes_are_independent_of_runtime_field_size(self):
        encoder = Encoder(_spec(), k=2)
        decoder = Decoder(encoder)
        decoder.eval()
        parameters = {
            name: tuple(parameter.shape)
            for name, parameter in decoder.named_parameters()
        }
        token_vectors = torch.randn(2, 2, 4)

        short = decoder(
            token_vectors,
            torch.arange(5),
        )
        long = decoder(
            token_vectors,
            torch.arange(11),
        )
        prefixes = decoder.prefixes(
            torch.randn(2, 6, 4),
            torch.arange(5),
            (2, 6),
        )

        self.assertEqual(short.shape, (2, 5, 8))
        self.assertEqual(long.shape, (2, 11, 8))
        self.assertEqual(prefixes.shape, (2, 2, 5, 8))
        self.assertEqual(
            {
                name: tuple(parameter.shape)
                for name, parameter in decoder.named_parameters()
            },
            parameters,
        )

    def test_selected_prefix_matches_separate_decode_and_trains_jointly(self):
        torch.manual_seed(12)
        spec = _spec()
        encoder = Encoder(spec, k=2)
        decoder = Decoder(encoder)
        vocabulary = CodexIIIVocabulary(
            dimension=spec.codebook.dim,
            max_components=3,
            amplitudes=torch.tensor([-1.0, 1.0]),
        )
        tokenizer = CodexIIITokenizer(vocabulary)
        coefficients = torch.randn(4, 5, spec.width.brick)
        ordinals = torch.arange(5)
        vectors = encoder(coefficients, ordinals, code_count=8)
        tokenization = tokenizer(vectors)
        reconstructions = decoder.prefixes(
            tokenization.passthrough,
            ordinals,
            (3, 8),
        )
        separately = decoder(
            tokenization.passthrough[:, :3],
            ordinals,
        )
        self.assertTrue(
            torch.allclose(reconstructions[0], separately, atol=1e-6)
        )

        (reconstructions[-1] - coefficients).square().mean().backward()
        gradients = (
            encoder.transform.blocks[0].f.gate.grad,
            tokenizer.router_weight.grad,
            vocabulary.frames.grad,
        )
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())


if __name__ == "__main__":
    unittest.main()
