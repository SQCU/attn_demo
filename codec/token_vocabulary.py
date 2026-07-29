import itertools
import math

import torch

from src.dnn.modules.identity_lift import IdentityGatedOrthogonalFrames


class SparseFactorizedVocabulary(torch.nn.Module):
    """One categorical vocabulary whose embedding matrix is never materialized.

    Let ``B_s`` be ``components`` learned component tables with
    ``component_entries`` rows.  The ordinary VQ embedding matrix ``E`` has one
    row for every Cartesian choice of component rows:

        E[t] = sum_s B_s[index(t, s)].

    Equivalently E = C B, where every row of C has one nonzero in each
    component block.  ``E`` is a single ``[vocabulary_size, dimension]``
    matrix algebraically.  Its sparse factorization is an implementation of
    that matrix, not an extra token axis exposed to the codec.

    The component tables begin as the previous axis/amplitude atoms.  An
    optional shared analysis/embedding lift gives every private component an
    identity-gated orthogonal coordinate frame.  The same table is used for
    VQ search and decoder embedding: there is no independently drifting
    decoder map and no scale/shear gauge.
    """

    def __init__(
        self,
        *,
        dimension: int,
        component_entries: int,
        components: int,
        amplitudes: torch.Tensor,
        trainable_amplitudes: bool,
        learnable_transforms: bool = True,
        transform_seed: int = 0,
    ):
        super().__init__()
        levels = torch.as_tensor(amplitudes)
        if levels.ndim != 1 or levels.numel() == 0:
            raise ValueError("amplitudes must contain at least one scalar level")
        if not torch.is_floating_point(levels):
            levels = levels.to(torch.get_default_dtype())
        if not torch.isfinite(levels).all():
            raise ValueError("every amplitude must be finite")
        if torch.any(levels == 0):
            raise ValueError(
                "zero is not an axis amplitude: it duplicates the origin"
            )
        if torch.unique(levels).numel() != levels.numel():
            raise ValueError("amplitude levels must be distinct")
        if dimension <= 0:
            raise ValueError("embedding dimension must be positive")
        if component_entries != dimension * levels.numel():
            raise ValueError(
                "component_entries must equal dimension times amplitude count"
            )
        if components <= 0:
            raise ValueError("a token must contain at least one sparse component")

        vocabulary_size = component_entries**components
        if vocabulary_size > torch.iinfo(torch.int64).max:
            raise ValueError(
                "the categorical vocabulary must fit in a signed 64-bit row index"
            )

        self.dimension = int(dimension)
        self.component_entries = int(component_entries)
        self.components = int(components)
        self.vocabulary_size = int(vocabulary_size)
        self.bits_per_token = math.log2(self.vocabulary_size)

        if trainable_amplitudes:
            self.amplitudes = torch.nn.Parameter(levels.clone())
        else:
            self.register_buffer("amplitudes", levels.clone())

        self.slice_lift = IdentityGatedOrthogonalFrames(
            self.components,
            self.dimension,
            learnable=learnable_transforms,
            initialization_seed=transform_seed,
        )

        # Row strides only name rows of E. They are kept as an explicit buffer
        # so all row addressing lives here and no encoder/decoder grows a
        # factor or "stage" axis.
        strides = [
            self.component_entries**power
            for power in reversed(range(self.components))
        ]
        self.register_buffer(
            "_row_strides",
            torch.tensor(strides, dtype=torch.int64),
            persistent=False,
        )

    def base_table(self) -> torch.Tensor:
        """The structured initialization table, [component_entries, dimension]."""
        axes = torch.eye(
            self.dimension,
            dtype=self.amplitudes.dtype,
            device=self.amplitudes.device,
        )
        return (
            axes[:, None, :] * self.amplitudes[None, :, None]
        ).reshape(self.component_entries, self.dimension)

    def component_tables(self) -> torch.Tensor:
        """Shared VQ-search/embedding blocks, ``[s, entries, dimension]``."""
        return self.slice_lift(self.base_table())

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Sparse row coordinates of E, private to the vocabulary operator."""
        if not torch.is_floating_point(token_ids) and token_ids.dtype != torch.bool:
            ids = token_ids.to(torch.int64)
        else:
            raise TypeError("categorical token ids must have an integer dtype")
        if torch.any(ids < 0) or torch.any(ids >= self.vocabulary_size):
            raise ValueError("a token id lies outside the categorical vocabulary")
        strides = self._row_strides.to(ids.device)
        return (ids[..., None] // strides) % self.component_entries

    def row_ids(self, component_ids: torch.Tensor) -> torch.Tensor:
        """Name sparse rows of E with one scalar categorical index."""
        if component_ids.shape[-1] != self.components:
            raise ValueError(
                "sparse row coordinates must end in the component count"
            )
        if torch.is_floating_point(component_ids) or component_ids.dtype == torch.bool:
            raise TypeError("sparse row coordinates must have an integer dtype")
        coordinates = component_ids.to(torch.int64)
        if torch.any(coordinates < 0) or torch.any(
            coordinates >= self.component_entries
        ):
            raise ValueError("a sparse row coordinate lies outside its block")
        strides = self._row_strides.to(coordinates.device)
        return (coordinates * strides).sum(dim=-1)

    def embedding_slices(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Expose the private delta slices of one Cartesian-product row."""
        component_ids = self.row_components(token_ids)
        tables = self.component_tables()
        slices = []
        for component in range(self.components):
            slices.append(
                torch.nn.functional.embedding(
                    component_ids[..., component],
                    tables[component],
                )
            )
        return torch.stack(slices, dim=-2)

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Apply the legacy parallel-sum readout of one categorical row."""
        return self.embedding_slices(token_ids).sum(dim=-2)

    # ``synthesis`` preserves the useful name used by the codec wrappers while
    # retaining the ordinary embedding contract: scalar ids -> vectors.
    synthesis = embedding

    def dense_matrix(self) -> torch.Tensor:
        """Materialize E for tiny test vocabularies only."""
        if self.vocabulary_size > 1_000_000:
            raise ValueError("refusing to materialize a large categorical vocabulary")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.amplitudes.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, components={self.components}, "
            f"component_entries={self.component_entries}"
        )


class LookupFreeBinaryVocabulary(torch.nn.Module):
    """A 2**bits categorical embedding E = C B with no row table.

    C contains every sign vector in {-1, +1}**bits. B is a learned,
    well-conditioned linear map into the decoder vector space. A scalar token
    selects one row of C; applying E^T produces exactly one decoder vector.
    """

    def __init__(
        self,
        *,
        dimension: int,
        bits: int,
        initial_scale: float,
    ):
        super().__init__()
        if dimension <= 0:
            raise ValueError("embedding dimension must be positive")
        if bits <= 0 or bits > 62:
            raise ValueError("binary vocabulary width must lie in [1, 62]")
        if bits > dimension:
            raise ValueError(
                "row-orthogonal binary embedding requires bits <= dimension"
            )
        if initial_scale <= 0.0:
            raise ValueError("initial binary coefficient scale must be positive")

        source = torch.randn(dimension, bits, dtype=torch.get_default_dtype())
        frame = torch.linalg.qr(source, mode="reduced").Q.transpose(0, 1)
        self.frame = torch.nn.Parameter(frame.contiguous())
        self.log_scales = torch.nn.Parameter(
            torch.full(
                (bits,),
                math.log(initial_scale),
                dtype=frame.dtype,
            )
        )
        self.dimension = int(dimension)
        self.bits = int(bits)
        self.components = int(bits)
        self.component_entries = 2
        self.vocabulary_size = 1 << bits
        self.bits_per_token = float(bits)
        self.register_buffer(
            "_bit_weights",
            (1 << torch.arange(bits, dtype=torch.int64)),
            persistent=False,
        )

    def basis(self) -> torch.Tensor:
        return torch.linalg.qr(
            self.frame.transpose(0, 1).float(),
            mode="reduced",
        ).Q.transpose(0, 1).to(self.frame.dtype)

    def scales(self) -> torch.Tensor:
        return self.log_scales.clamp(-8.0, 8.0).exp()

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(token_ids) or token_ids.dtype == torch.bool:
            raise TypeError("categorical token ids must have an integer dtype")
        ids = token_ids.to(torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.vocabulary_size):
            raise ValueError("a token id lies outside the binary vocabulary")
        shifts = torch.arange(
            self.bits,
            dtype=torch.int64,
            device=ids.device,
        )
        return ((ids[..., None] >> shifts) & 1).to(torch.int64)

    def row_ids(self, components: torch.Tensor) -> torch.Tensor:
        if components.shape[-1] != self.bits:
            raise ValueError("binary rows must end in the configured bit width")
        if torch.is_floating_point(components) or components.dtype == torch.bool:
            raise TypeError("binary row coordinates must have an integer dtype")
        if torch.any((components != 0) & (components != 1)):
            raise ValueError("binary row coordinates must be zero or one")
        weights = self._bit_weights.to(components.device)
        return (components.to(torch.int64) * weights).sum(dim=-1)

    def signs(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.row_components(token_ids).to(self.frame.dtype).mul(2.0).sub(1.0)

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        coefficients = self.signs(token_ids) * self.scales()
        return torch.einsum("...b,bd->...d", coefficients, self.basis())

    synthesis = embedding

    def dense_matrix(self) -> torch.Tensor:
        if self.vocabulary_size > 1_000_000:
            raise ValueError("refusing to materialize a large categorical vocabulary")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.frame.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, factorization=binary_E_equals_C_B"
        )


class LookupFreeScalarVocabulary(torch.nn.Module):
    """Cartesian finite-scalar rows followed by a learned orthogonal map."""

    def __init__(
        self,
        *,
        dimension: int,
        factors: int,
        levels: int,
        initial_scale: float,
    ):
        super().__init__()
        if dimension <= 0 or factors <= 0 or levels <= 1:
            raise ValueError(
                "dimension/factors must be positive and levels must exceed one"
            )
        if factors > dimension:
            raise ValueError(
                "row-orthogonal scalar embedding requires factors <= dimension"
            )
        if initial_scale <= 0.0:
            raise ValueError("initial scalar coefficient scale must be positive")
        vocabulary_size = levels**factors
        if vocabulary_size > torch.iinfo(torch.int64).max:
            raise ValueError("finite-scalar vocabulary exceeds int64 row names")

        source = torch.randn(dimension, factors, dtype=torch.get_default_dtype())
        frame = torch.linalg.qr(source, mode="reduced").Q.transpose(0, 1)
        self.frame = torch.nn.Parameter(frame.contiguous())
        self.log_scales = torch.nn.Parameter(
            torch.full(
                (factors,),
                math.log(initial_scale),
                dtype=frame.dtype,
            )
        )
        centered_levels = (
            torch.arange(levels, dtype=frame.dtype) - (levels - 1) / 2.0
        )
        self.register_buffer("scalar_levels", centered_levels)
        self.dimension = int(dimension)
        self.factors = int(factors)
        self.levels = int(levels)
        self.components = int(factors)
        self.component_entries = int(levels)
        self.vocabulary_size = int(vocabulary_size)
        self.bits_per_token = math.log2(self.vocabulary_size)
        strides = [levels**power for power in range(factors)]
        self.register_buffer(
            "_row_strides",
            torch.tensor(strides, dtype=torch.int64),
            persistent=False,
        )

    def basis(self) -> torch.Tensor:
        return torch.linalg.qr(
            self.frame.transpose(0, 1).float(),
            mode="reduced",
        ).Q.transpose(0, 1).to(self.frame.dtype)

    def scales(self) -> torch.Tensor:
        return self.log_scales.clamp(-8.0, 8.0).exp()

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(token_ids) or token_ids.dtype == torch.bool:
            raise TypeError("categorical token ids must have an integer dtype")
        ids = token_ids.to(torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.vocabulary_size):
            raise ValueError("a token id lies outside the scalar vocabulary")
        strides = self._row_strides.to(ids.device)
        return (ids[..., None] // strides) % self.levels

    def row_ids(self, components: torch.Tensor) -> torch.Tensor:
        if components.shape[-1] != self.factors:
            raise ValueError("scalar rows must end in the configured factor count")
        if torch.is_floating_point(components) or components.dtype == torch.bool:
            raise TypeError("scalar row coordinates must have an integer dtype")
        if torch.any(components < 0) or torch.any(components >= self.levels):
            raise ValueError("a scalar row coordinate lies outside its levels")
        return (
            components.to(torch.int64)
            * self._row_strides.to(components.device)
        ).sum(dim=-1)

    def coefficients(self, token_ids: torch.Tensor) -> torch.Tensor:
        components = self.row_components(token_ids)
        levels = torch.nn.functional.embedding(
            components,
            self.scalar_levels[:, None],
        ).squeeze(-1)
        return levels * self.scales()

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.einsum(
            "...f,fd->...d",
            self.coefficients(token_ids),
            self.basis(),
        )

    synthesis = embedding

    def dense_matrix(self) -> torch.Tensor:
        if self.vocabulary_size > 1_000_000:
            raise ValueError("refusing to materialize a large categorical vocabulary")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.frame.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, factors={self.factors}, "
            f"levels={self.levels}, factorization=scalar_E_equals_C_B"
        )


class RoutedNVFP4Vocabulary(torch.nn.Module):
    """One categorical E = C B with top-k sparse, four-bit rows.

    Every row of ``C`` has ``active`` routed coordinates.  Each routed
    coordinate contains one value from a fixed 16-entry NVFP4-style E2M1
    table; all other coordinates are exactly zero.  A row is named by one
    scalar integer:

        token = support_rank * 16**active + value_rank.

    The support rank is combinatorial rather than a second token stream.
    ``B`` is a learned orthogonal change of basis.  Consequently the public
    decoder operation remains the ordinary VQ embedding lookup
    ``token -> E[token]`` even though the enormous matrix E is applied through
    its sparse factorization.

    The two numerical zero encodings deliberately retain the 16-code nibble
    contract.  They produce duplicate rows, just as signed zero does in an
    actual floating-point alphabet; they cannot smuggle extra precision into
    the reconstructed vector.
    """

    _E2M1 = (
        -6.0,
        -4.0,
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
    )

    def __init__(
        self,
        *,
        dimension: int,
        active: int,
        level_scale: float,
    ):
        super().__init__()
        if dimension <= 0:
            raise ValueError("embedding dimension must be positive")
        if active <= 0 or active > dimension:
            raise ValueError(
                "routed active-coordinate count must lie in [1, dimension]"
            )
        if level_scale <= 0.0 or not math.isfinite(level_scale):
            raise ValueError("the fixed four-bit level scale must be finite and positive")

        alphabet_size = len(self._E2M1)
        support_count = math.comb(dimension, active)
        value_rows = alphabet_size**active
        vocabulary_size = support_count * value_rows
        if vocabulary_size > torch.iinfo(torch.int64).max:
            raise ValueError("routed four-bit vocabulary exceeds int64 row names")

        source = torch.randn(
            dimension,
            dimension,
            dtype=torch.get_default_dtype(),
        )
        frame = torch.linalg.qr(source, mode="reduced").Q.transpose(0, 1)
        self.frame = torch.nn.Parameter(frame.contiguous())
        self.register_buffer(
            "scalar_levels",
            torch.tensor(self._E2M1, dtype=frame.dtype) * level_scale,
        )

        # Colexicographic ranks make support -> scalar arithmetic cheap:
        # rank({s_j}) = sum_j choose(s_j, j + 1).  A small inverse table makes
        # scalar -> support a single embedding operation at decode time.
        combinations = torch.tensor(
            list(itertools.combinations(range(dimension), active)),
            dtype=torch.int64,
        )
        binomials = torch.zeros(
            dimension,
            active,
            dtype=torch.int64,
        )
        for coordinate in range(dimension):
            for slot in range(active):
                binomials[coordinate, slot] = math.comb(
                    coordinate,
                    slot + 1,
                )
        ranks = binomials[
            combinations,
            torch.arange(active, dtype=torch.int64),
        ].sum(dim=-1)
        support_table = torch.empty_like(combinations)
        support_table[ranks] = combinations
        self.register_buffer(
            "_support_table",
            support_table,
            persistent=False,
        )
        self.register_buffer(
            "_support_binomials",
            binomials,
            persistent=False,
        )
        self.register_buffer(
            "_value_strides",
            alphabet_size ** torch.arange(active, dtype=torch.int64),
            persistent=False,
        )

        self.dimension = int(dimension)
        self.active = int(active)
        self.components = int(active)
        self.component_entries = int(alphabet_size)
        self.alphabet_size = int(alphabet_size)
        self.support_count = int(support_count)
        self.value_rows = int(value_rows)
        self.vocabulary_size = int(vocabulary_size)
        self.bits_per_token = math.log2(self.vocabulary_size)
        self.level_scale = float(level_scale)

    def basis(self) -> torch.Tensor:
        """A square orthogonal B, retracted without an ill-conditioned inverse."""
        return torch.linalg.qr(
            self.frame.transpose(0, 1).float(),
            mode="reduced",
        ).Q.transpose(0, 1).to(self.frame.dtype)

    def _checked_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(token_ids) or token_ids.dtype == torch.bool:
            raise TypeError("categorical token ids must have an integer dtype")
        ids = token_ids.to(torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.vocabulary_size):
            raise ValueError("a token id lies outside the routed vocabulary")
        return ids

    def row_support(self, token_ids: torch.Tensor) -> torch.Tensor:
        ids = self._checked_ids(token_ids)
        support_rank = ids // self.value_rows
        return torch.nn.functional.embedding(
            support_rank,
            self._support_table,
        )

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return the internal four-bit value nibbles, never extra tokens."""
        ids = self._checked_ids(token_ids)
        value_rank = ids % self.value_rows
        strides = self._value_strides.to(ids.device)
        return (value_rank[..., None] // strides) % self.alphabet_size

    def support_rank(self, support: torch.Tensor) -> torch.Tensor:
        if support.shape[-1] != self.active:
            raise ValueError("routed support must end in the active count")
        if torch.is_floating_point(support) or support.dtype == torch.bool:
            raise TypeError("routed support coordinates must be integers")
        coordinates = support.to(torch.int64)
        if torch.any(coordinates < 0) or torch.any(coordinates >= self.dimension):
            raise ValueError("a routed support coordinate lies outside the vector")
        if torch.any(coordinates[..., 1:] <= coordinates[..., :-1]):
            raise ValueError("routed support coordinates must be strictly increasing")
        slots = torch.arange(
            self.active,
            dtype=torch.int64,
            device=coordinates.device,
        )
        return self._support_binomials.to(coordinates.device)[
            coordinates,
            slots,
        ].sum(dim=-1)

    def row_ids(
        self,
        support: torch.Tensor,
        components: torch.Tensor,
    ) -> torch.Tensor:
        if components.shape != support.shape:
            raise ValueError("support and four-bit value rows must have equal shape")
        if torch.is_floating_point(components) or components.dtype == torch.bool:
            raise TypeError("four-bit row coordinates must be integers")
        values = components.to(torch.int64)
        if torch.any(values < 0) or torch.any(values >= self.alphabet_size):
            raise ValueError("a four-bit coordinate lies outside its nibble table")
        value_rank = (
            values * self._value_strides.to(values.device)
        ).sum(dim=-1)
        return self.support_rank(support) * self.value_rows + value_rank

    def coefficients(self, token_ids: torch.Tensor) -> torch.Tensor:
        support = self.row_support(token_ids)
        components = self.row_components(token_ids)
        values = torch.nn.functional.embedding(
            components,
            self.scalar_levels[:, None],
        ).squeeze(-1)
        coefficients = torch.zeros(
            *token_ids.shape,
            self.dimension,
            dtype=self.scalar_levels.dtype,
            device=token_ids.device,
        )
        return coefficients.scatter(-1, support, values)

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.einsum(
            "...d,de->...e",
            self.coefficients(token_ids),
            self.basis(),
        )

    synthesis = embedding

    def dense_matrix(self) -> torch.Tensor:
        if self.vocabulary_size > 1_000_000:
            raise ValueError("refusing to materialize a large categorical vocabulary")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.frame.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, active={self.active}, "
            f"alphabet=nvfp4_e2m1_x_{self.level_scale:g}, "
            "factorization=routed_sparse_E_equals_C_B"
        )
