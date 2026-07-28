import math

import torch

from codec.encoder_codex_ii import FactorizedTokenQuantizer
from codec.token_vocabulary import (
    LookupFreeBinaryVocabulary,
    LookupFreeScalarVocabulary,
    RoutedNVFP4Vocabulary,
)
from codec.tokenizer import (
    LookupFreeBinaryTokenizer,
    LookupFreeScalarTokenizer,
    RoutedNVFP4Tokenizer,
)


def _legacy_greedy(vectors, centers, components):
    residual = vectors
    selected_ids = []
    quantized = torch.zeros_like(vectors)
    for _ in range(components):
        scores = (
            2.0 * torch.einsum("...d,kd->...k", residual, centers)
            - centers.square().sum(dim=-1)
        )
        index = scores.argmax(dim=-1)
        selected = torch.nn.functional.embedding(index, centers)
        selected_ids.append(index)
        quantized = quantized + selected
        residual = residual - selected
    return torch.stack(selected_ids, dim=-1), quantized


def test_one_scalar_token_is_exactly_the_old_four_component_vector():
    amplitudes = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    tokenizer = FactorizedTokenQuantizer(
        dimension=3,
        component_entries=12,
        components=4,
        amplitudes=amplitudes,
        trainable_amplitudes=True,
        learnable_transforms=False,
    )
    vectors = torch.randn(2, 5, 3)
    old_ids, old_vectors = _legacy_greedy(
        vectors,
        tokenizer.vocabulary.base_table(),
        4,
    )
    result = tokenizer(vectors)

    assert result.ids.shape == (2, 5)
    assert result.quantized.shape == vectors.shape
    assert torch.equal(
        tokenizer.vocabulary.row_components(result.ids),
        old_ids,
    )
    assert torch.equal(result.quantized, old_vectors)
    assert torch.equal(tokenizer.synthesis(result.ids), old_vectors)
    assert tokenizer.vocabulary_size == 12**4
    assert tokenizer.bits_per_token == math.log2(12**4)


def test_beam_search_selects_the_nearest_row_of_a_small_vocabulary():
    tokenizer = FactorizedTokenQuantizer(
        dimension=2,
        component_entries=4,
        components=2,
        amplitudes=torch.tensor([-1.0, 1.0]),
        trainable_amplitudes=True,
        beam_width=4,
        learnable_transforms=True,
    )
    with torch.no_grad():
        tokenizer.vocabulary.transforms[0].copy_(
            torch.tensor([[1.0, 0.3], [-0.2, 0.7]])
        )
        tokenizer.vocabulary.transforms[1].copy_(
            torch.tensor([[0.4, -0.8], [1.1, 0.2]])
        )
    tokenizer.eval()
    vectors = torch.randn(3, 7, 2)
    result = tokenizer(vectors)
    dense = tokenizer.vocabulary.dense_matrix()
    expected = torch.cdist(vectors, dense).argmin(dim=-1)

    assert torch.equal(result.ids, expected)
    assert torch.allclose(result.quantized, dense[expected])


def test_oriented_vq_ste_trains_encoder_and_factorized_embedding():
    tokenizer = FactorizedTokenQuantizer(
        dimension=4,
        component_entries=8,
        components=3,
        amplitudes=torch.tensor([-1.0, 1.0]),
        trainable_amplitudes=True,
        learnable_transforms=True,
    )
    vectors = torch.randn(2, 6, 4, requires_grad=True)
    result = tokenizer(vectors)
    loss = (
        result.passthrough.square().mean()
        + result.commitment_residual.square().mean()
        + result.codebook_residual.square().mean()
    )
    loss.backward()

    assert vectors.grad is not None
    assert torch.isfinite(vectors.grad).all()
    assert vectors.grad.norm() > 0
    assert tokenizer.vocabulary.amplitudes.grad is not None
    assert tokenizer.vocabulary.amplitudes.grad.norm() > 0
    assert tokenizer.vocabulary.transforms.grad is not None
    assert tokenizer.vocabulary.transforms.grad.norm() > 0


def test_lookup_free_sign_unembedding_is_exact_nearest_vq():
    vocabulary = LookupFreeBinaryVocabulary(
        dimension=4,
        bits=3,
        initial_scale=0.4,
    )
    tokenizer = LookupFreeBinaryTokenizer(
        vocabulary,
        straight_through_temperature=0.5,
        max_tokens=7,
        routing_momentum=0.05,
        routing_epsilon=1e-6,
    )
    tokenizer.eval()
    vectors = torch.randn(2, 7, 4)
    result = tokenizer(vectors)
    dense = vocabulary.dense_matrix()
    expected = torch.cdist(vectors, dense).argmin(dim=-1)

    assert result.ids.shape == (2, 7)
    assert torch.equal(result.ids, expected)
    assert torch.allclose(result.quantized, dense[expected], atol=1e-6)


def test_lookup_free_sign_ste_reaches_encoder_and_tied_embedding():
    vocabulary = LookupFreeBinaryVocabulary(
        dimension=6,
        bits=4,
        initial_scale=0.25,
    )
    tokenizer = LookupFreeBinaryTokenizer(
        vocabulary,
        straight_through_temperature=0.5,
        max_tokens=5,
        routing_momentum=0.05,
        routing_epsilon=1e-6,
    )
    vectors = torch.randn(2, 5, 6, requires_grad=True)
    result = tokenizer(vectors)
    result.passthrough.square().mean().backward()

    assert vectors.grad is not None and vectors.grad.norm() > 0
    assert vocabulary.frame.grad is not None
    assert torch.isfinite(vocabulary.frame.grad).all()
    assert vocabulary.frame.grad.norm() > 0
    assert vocabulary.log_scales.grad is not None
    assert vocabulary.log_scales.grad.norm() > 0


def test_finite_scalar_factorization_is_exact_nearest_full_vocabulary():
    vocabulary = LookupFreeScalarVocabulary(
        dimension=4,
        factors=3,
        levels=4,
        initial_scale=0.2,
    )
    tokenizer = LookupFreeScalarTokenizer(
        vocabulary,
        straight_through_temperature=0.25,
    )
    tokenizer.eval()
    vectors = torch.randn(2, 5, 4)
    result = tokenizer(vectors)
    dense = vocabulary.dense_matrix()
    expected = torch.cdist(vectors, dense).argmin(dim=-1)

    assert vocabulary.vocabulary_size == 4**3
    assert result.ids.shape == (2, 5)
    assert torch.equal(result.ids, expected)
    assert torch.allclose(result.quantized, dense[expected], atol=1e-6)


def test_finite_scalar_soft_ste_trains_tied_unembedding():
    vocabulary = LookupFreeScalarVocabulary(
        dimension=5,
        factors=4,
        levels=4,
        initial_scale=0.2,
    )
    tokenizer = LookupFreeScalarTokenizer(
        vocabulary,
        straight_through_temperature=0.25,
    )
    vectors = torch.randn(3, 6, 5, requires_grad=True)
    result = tokenizer(vectors)
    result.passthrough.square().mean().backward()

    assert vectors.grad is not None and vectors.grad.norm() > 0
    assert vocabulary.frame.grad is not None
    assert torch.isfinite(vocabulary.frame.grad).all()
    assert vocabulary.frame.grad.norm() > 0
    assert vocabulary.log_scales.grad is not None
    assert vocabulary.log_scales.grad.norm() > 0


def test_routed_nvfp4_scalar_rows_round_trip_support_and_nibbles():
    vocabulary = RoutedNVFP4Vocabulary(
        dimension=6,
        active=2,
        level_scale=0.5,
    )
    support = torch.tensor(
        [
            [[0, 5], [1, 4], [2, 3]],
            [[0, 1], [2, 5], [3, 4]],
        ]
    )
    nibbles = torch.tensor(
        [
            [[0, 15], [3, 12], [7, 8]],
            [[1, 14], [5, 10], [6, 9]],
        ]
    )
    token_ids = vocabulary.row_ids(support, nibbles)

    assert token_ids.shape == support.shape[:-1]
    assert torch.equal(vocabulary.row_support(token_ids), support)
    assert torch.equal(vocabulary.row_components(token_ids), nibbles)
    assert vocabulary.vocabulary_size == math.comb(6, 2) * 16**2
    assert vocabulary.bits_per_token == math.log2(
        math.comb(6, 2) * 16**2
    )

    coefficients = vocabulary.coefficients(token_ids)
    expected = torch.zeros_like(coefficients).scatter(
        -1,
        support,
        torch.nn.functional.embedding(
            nibbles,
            vocabulary.scalar_levels[:, None],
        ).squeeze(-1),
    )
    assert torch.equal(coefficients, expected)
    assert torch.allclose(
        vocabulary.embedding(token_ids),
        expected @ vocabulary.basis(),
        atol=1e-6,
    )


def test_zero_initialized_topk_router_is_exact_nearest_routed_row():
    vocabulary = RoutedNVFP4Vocabulary(
        dimension=4,
        active=2,
        level_scale=0.5,
    )
    tokenizer = RoutedNVFP4Tokenizer(
        vocabulary,
        router_temperature=0.2,
        value_temperature=0.25,
        routing_epsilon=1e-6,
    )
    tokenizer.eval()
    vectors = torch.randn(2, 7, 4)
    result = tokenizer(vectors)
    dense = vocabulary.dense_matrix()
    expected = torch.cdist(vectors, dense).argmin(dim=-1)
    expected_error = torch.gather(
        torch.cdist(vectors, dense),
        -1,
        expected[..., None],
    ).squeeze(-1)
    actual_error = (vectors - result.quantized).norm(dim=-1)

    # Signed zero produces duplicate row names, so compare exact minimum
    # distortion rather than requiring one arbitrary duplicate ID.
    assert torch.allclose(actual_error, expected_error, atol=2e-6, rtol=2e-6)
    assert torch.allclose(
        result.quantized,
        vocabulary.embedding(result.ids),
        atol=1e-6,
    )


def test_routed_nvfp4_ste_trains_input_basis_and_support_router():
    vocabulary = RoutedNVFP4Vocabulary(
        dimension=7,
        active=3,
        level_scale=0.5,
    )
    tokenizer = RoutedNVFP4Tokenizer(
        vocabulary,
        router_temperature=0.2,
        value_temperature=0.25,
        routing_epsilon=1e-6,
    )
    vectors = torch.randn(3, 5, 7, requires_grad=True)
    result = tokenizer(vectors)
    target = torch.randn_like(result.passthrough)
    (result.passthrough * target).mean().backward()

    assert vectors.grad is not None
    assert torch.isfinite(vectors.grad).all()
    assert vectors.grad.norm() > 0
    assert vocabulary.frame.grad is not None
    assert torch.isfinite(vocabulary.frame.grad).all()
    assert vocabulary.frame.grad.norm() > 0
    assert tokenizer.router.weight.grad is not None
    assert torch.isfinite(tokenizer.router.weight.grad).all()
    assert tokenizer.router.weight.grad.norm() > 0


def test_routed_nvfp4_has_no_precision_or_dynamic_range_escape_hatch():
    vocabulary = RoutedNVFP4Vocabulary(
        dimension=8,
        active=3,
        level_scale=0.5,
    )
    tokenizer = RoutedNVFP4Tokenizer(
        vocabulary,
        router_temperature=0.2,
        value_temperature=0.25,
        routing_epsilon=1e-6,
    )
    tokenizer.eval()
    vectors = torch.randn(2, 4, 8) * 1e12
    result = tokenizer(vectors)
    coefficients = vocabulary.coefficients(result.ids)
    nonzero = coefficients != 0

    assert torch.all(nonzero.sum(dim=-1) <= vocabulary.active)
    assert coefficients.abs().max() == vocabulary.scalar_levels.abs().max()
    assert torch.isin(coefficients, vocabulary.scalar_levels).all()
    assert not any(
        "scale" in name
        for name, _ in vocabulary.named_parameters()
    )
