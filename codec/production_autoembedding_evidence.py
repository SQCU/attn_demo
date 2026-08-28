"""Bound the retained joint production-autoembedding evidence pair."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from codec import task_basis_formats as format_schema
from codec.literal_numeric import literal_integer, literal_real
from codec.production_autoembedding_binding import (
    CHECKPOINT_NAMES,
    PRODUCTION_AUTOEMBEDDING_FIGURE_NAME,
    PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME,
    ProductionAutoembeddingCheckpointBinding,
    ProductionAutoembeddingEvidenceReference,
)
from codec.production_autoembedding_contract import (
    PRODUCTION_AUTOEMBEDDING_SOURCE_CASES,
    SerializedMetricRelationEvidenceSchema,
    production_autoembedding_contract_sha256,
    production_autoembedding_member_name,
    production_autoembedding_source_evidence_schema,
)
from codec.task_basis_formats import (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
)
from codec.task_basis_evidence_receipt import (
    task_basis_artifact_receipt,
)
from src.data import production_autoembedding_schema as auto_schema
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
    PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
    PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
)


PRODUCTION_AUTOEMBEDDING_SERIES_SCHEMA = (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT
)


class _TrainingPoint(NamedTuple):
    step: int
    seconds: float


class _RelationCoverage(NamedTuple):
    selected_scalars: tuple[int, ...]
    out_of_bound_scalars: tuple[int, ...]
    nonfinite_scalars: tuple[int, ...]


class _SourceCoordinate(NamedTuple):
    source_case: str
    source_identity: int


class _PolicyCoordinate(NamedTuple):
    name: str
    critical_epsilon: float
    child_logit_tail_mass: float


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            match source.read(1024 * 1024):
                case b"":
                    return digest.hexdigest()
                case block:
                    digest.update(block)


def _artifact(path: Path, maximum: int) -> ProductionAutoembeddingEvidenceReference:
    match path.is_file(), path.is_symlink():
        case True, False:
            size = path.stat().st_size
        case malformed:
            raise FileNotFoundError(f"artifact is not ordinary: {malformed!r}")
    match 0 < size <= maximum:
        case True:
            return ProductionAutoembeddingEvidenceReference(
                path,
                size,
                _sha256_path(path),
            )
        case False:
            raise ValueError(f"artifact size is inadmissible: {size}")


def _source_artifact_references(
    value: object,
    output_directory: Path,
    repository_root: Path,
) -> tuple[ProductionAutoembeddingEvidenceReference, ...]:
    match value:
        case list() as records:
            pass
        case malformed:
            raise TypeError(
                f"source artifact inventory is malformed: {malformed!r}"
            )
    retained = []
    artifact_root = output_directory / "artifacts"
    for record in records:
        match record:
            case {
                "path": str() as path,
                "size": size_value,
                "sha256": str() as sha256,
            }:
                reference = _reference(path)
                size = literal_integer(size_value, "source artifact byte count")
            case malformed:
                raise ValueError(
                    f"source artifact record is malformed: {malformed!r}"
                )
        match reference.is_relative_to(artifact_root):
            case True:
                artifact = _artifact(
                    repository_root / reference,
                    2 * 1024 * 1024 * 1024,
                )
            case False:
                raise ValueError(
                    "source artifact escaped the production-autoembedding "
                    f"mapping: {reference}"
                )
        match (artifact.size, artifact.sha256) == (size, sha256):
            case True:
                retained.append(
                    ProductionAutoembeddingEvidenceReference(
                        reference,
                        artifact.size,
                        artifact.sha256,
                    )
                )
            case False:
                raise ValueError(
                    f"source artifact receipt shifted for {reference}"
                )
    retained_paths = tuple(artifact.path for artifact in retained)
    actual_paths = []
    root = repository_root / artifact_root
    match root.is_dir(), root.is_symlink():
        case True, False:
            pass
        case malformed:
            raise FileNotFoundError(
                "source artifact mapping is absent or not ordinary: "
                f"{malformed!r}"
            )
    for path in sorted(root.rglob("*")):
        match path.is_file(), path.is_symlink():
            case True, False:
                actual_paths.append(path.relative_to(repository_root))
            case False, False:
                pass
            case malformed:
                raise ValueError(
                    f"source artifact tree contains a symlink: {path}: "
                    f"{malformed!r}"
                )
    match retained_paths:
        case ():
            raise ValueError("source artifact inventory is empty")
        case _:
            pass
    match (
        len(set(retained_paths)) == len(retained_paths),
        tuple(sorted(retained_paths)) == tuple(actual_paths),
    ):
        case True, True:
            return tuple(retained)
        case malformed:
            raise ValueError(
                "source artifact inventory is duplicate or incomplete: "
                f"{malformed!r}"
            )


def _figure_artifact(path: Path) -> ProductionAutoembeddingEvidenceReference:
    artifact = _artifact(path, 64 * 1024 * 1024)
    with Image.open(path) as retained:
        retained.load()
        binding = retained.format, retained.mode, retained.size
    match binding:
        case "PNG", "RGB", (1380, 1978):
            return artifact
        case malformed:
            raise ValueError(
                f"production autoembedding figure is malformed: {malformed!r}"
            )


def _reference(value: object) -> Path:
    match value:
        case str() as reference:
            path = Path(reference)
        case malformed:
            raise TypeError(f"reference is not text: {malformed!r}")
    match path.is_absolute(), ".." in path.parts, path.parts:
        case False, False, (_first, *_remaining):
            return path
        case malformed:
            raise ValueError(f"reference is not repository-local: {malformed!r}")


def _unique_mapping(pairs: list[tuple[str, object]]) -> dict[str, object]:
    retained: dict[str, object] = {}
    for key, value in pairs:
        match key in retained:
            case False:
                retained[key] = value
            case True:
                raise ValueError(f"JSON repeats key {key!r}")
    return retained


def _retained_metric_distribution(
    value: object,
    *,
    row_count: int,
    retain_values: bool,
    scope: str,
) -> None:
    match value:
        case {
            "count": finite_count_value,
            "undefined_count": undefined_count_value,
            "values_retained": bool() as retained,
            "values": list() as values,
            **_statistics,
        }:
            finite_count = literal_integer(
                finite_count_value,
                f"{scope} finite metric count",
            )
            undefined_count = literal_integer(
                undefined_count_value,
                f"{scope} undefined metric count",
            )
        case malformed:
            raise ValueError(
                f"{scope} metric distribution is malformed: {malformed!r}"
            )
    match retain_values:
        case True:
            values_bound = len(values) == finite_count
        case False:
            values_bound = values == []
    match (
        finite_count >= 0,
        undefined_count >= 0,
        finite_count + undefined_count == row_count,
        retained == retain_values,
        values_bound,
    ):
        case True, True, True, True, True:
            pass
        case malformed:
            raise ValueError(
                f"{scope} metric distribution is unbound: {malformed!r}"
            )


def _retained_metric_coordinate_binding(
    value: object,
    axis_count: int,
    source_identity: int,
) -> tuple[bool, bool, bool]:
    match value:
        case [retained_source_identity, *_remaining] as coordinates:
            return (
                True,
                len(coordinates) == axis_count,
                literal_integer(
                    retained_source_identity,
                    "metric source identity",
                )
                == source_identity,
            )
        case _:
            return False, False, False


def _retained_metric_column_binding(
    value: object,
    row_count: int,
) -> bool:
    match value:
        case list() as column:
            return len(column) == row_count
        case _:
            return False


def _retained_metric_relation(
    value: object,
    schema: SerializedMetricRelationEvidenceSchema,
    source_identity: int,
    scope: str,
) -> None:
    match value:
        case {
            "basis": str() as basis,
            "retained_population_tables": list() as retained_tables,
            "tables": list() as tables,
        }:
            pass
        case malformed:
            raise ValueError(
                f"{scope} metric relation is malformed: {malformed!r}"
            )
    table_names = []
    for table in tables:
        match table:
            case {"name": str() as table_name}:
                table_names.append(table_name)
            case _:
                pass
    retained_table_names = tuple(table_names)
    expected_table_names = tuple(table.name for table in schema.tables)
    match (
        basis == schema.basis,
        tuple(retained_tables) == schema.retained_tables,
        retained_table_names == expected_table_names,
        len(retained_table_names) == len(tables),
    ):
        case True, True, True, True:
            pass
        case malformed:
            raise ValueError(
                f"{scope} metric relation identity shifted: {malformed!r}"
            )
    for table, table_schema in zip(tables, schema.tables, strict=True):
        match table:
            case {
                "name": str() as table_name,
                "axes": list() as axes,
                "population_retained": bool() as population_retained,
                "population_row_count": row_count_value,
                "coordinates": list() as coordinates,
                "columns": Mapping() as columns,
                "distributions": Mapping() as distributions,
            }:
                row_count = literal_integer(
                    row_count_value,
                    f"{scope}/{table_name} population row count",
                )
            case malformed:
                raise ValueError(
                    f"{scope} metric table is malformed: {malformed!r}"
                )
        expected_retention = table_schema.population_retained
        coordinate_binding = tuple(
            _retained_metric_coordinate_binding(
                row,
                len(axes),
                source_identity,
            )
            for row in coordinates
        )
        match expected_retention:
            case True:
                population_bound = len(coordinates) == row_count
                columns_bound = tuple(columns) == table_schema.metric_names
            case False:
                population_bound = coordinates == []
                columns_bound = tuple(columns) == ()
        match table_schema.name, row_count, coordinates:
            case (
                "document" | "secondary_document",
                1,
                [[retained_source_identity, *_remaining_coordinates]],
            ):
                document_bound = retained_source_identity == source_identity
            case "document" | "secondary_document", _, _:
                document_bound = False
            case _, _, _:
                document_bound = True
        match (
            table_name == table_schema.name,
            tuple(axes) == table_schema.axes,
            row_count >= 0,
            population_retained == expected_retention,
            population_bound,
            all(binding == (True, True, True) for binding in coordinate_binding),
            columns_bound,
            tuple(distributions) == table_schema.metric_names,
            document_bound,
            all(
                _retained_metric_column_binding(column, row_count)
                for column in columns.values()
            ),
        ):
            case True, True, True, True, True, True, True, True, True, True:
                pass
            case malformed:
                raise ValueError(
                    f"{scope} metric table is unbound: {table_name!r}: "
                    f"{malformed!r}"
                )
        for metric_name, distribution in distributions.items():
            _retained_metric_distribution(
                distribution,
                row_count=row_count,
                retain_values=expected_retention,
                scope=f"{scope}/{table_name}/{metric_name}",
            )


def _metric_number(value: object) -> float:
    match value:
        case bool():
            pass
        case (int() | float()) as number:
            return float(number)
        case _:
            pass
    raise TypeError(f"metric value is not numeric: {value!r}")


def _count_value(value: object) -> int:
    number = _metric_number(value)
    integer = int(number)
    match math.isfinite(number), number == integer, integer >= 0:
        case True, True, True:
            return integer
        case malformed:
            raise ValueError(f"metric value is not a count: {malformed!r}")


def _metric_columns(
    columns: Mapping[str, object],
    names: tuple[str, ...],
    row_count: int,
) -> dict[str, tuple[float, ...]]:
    retained = {}
    for name in names:
        match columns[name]:
            case list() as values:
                match len(values) == row_count:
                    case True:
                        retained[name] = tuple(
                            _metric_number(value) for value in values
                        )
                    case False:
                        raise ValueError(
                            f"metric column {name!r} has {len(values)} rows"
                        )
            case malformed:
                raise TypeError(
                    f"metric column {name!r} is malformed: {malformed!r}"
                )
    return retained


def _coefficient_signal_relation(
    value: object,
    source_identity: int,
) -> _RelationCoverage:
    match value:
        case {
            "basis": auto_schema.PRODUCTION_AUTOEMBEDDING_BASIS_NAME,
            "retained_population_tables": [
                "document",
                "projection_family",
                "population_coordinate",
            ],
            "tables": [
                Mapping() as document,
                Mapping() as projection,
                Mapping() as population,
            ],
        }:
            pass
        case malformed:
            raise ValueError(f"coefficient relation is malformed: {malformed!r}")
    match document, projection, population:
        case (
            {
                "name": "document",
                "axes": ["source_identity"],
                "population_row_count": document_count_value,
                "coordinates": list() as document_coordinates,
                "columns": Mapping() as document_columns,
            },
            {
                "name": "projection_family",
                "axes": [
                    "source_identity",
                    "projection_family",
                ],
                "population_row_count": projection_count_value,
                "coordinates": list() as projection_coordinates,
                "columns": Mapping() as projection_columns,
            },
            {
                "name": "population_coordinate",
                "axes": [
                    "source_identity",
                    "statistical_class_id",
                    "resolution_band_id",
                ],
                "population_row_count": population_count_value,
                "coordinates": list() as population_coordinates,
                "columns": Mapping() as population_columns,
            },
        ):
            document_count = literal_integer(
                document_count_value,
                "autoembedding document row count",
            )
            projection_count = literal_integer(
                projection_count_value,
                "autoembedding projection row count",
            )
            population_count = literal_integer(
                population_count_value,
                "autoembedding population row count",
            )
            binding = (
                document_count,
                projection_count,
                tuple(
                    tuple(
                        literal_integer(value, "autoembedding document coordinate")
                        for value in row
                    )
                    for row in document_coordinates
                ),
                tuple(
                    tuple(
                        literal_integer(value, "autoembedding projection coordinate")
                        for value in row
                    )
                    for row in projection_coordinates
                ),
                tuple(document_columns),
                tuple(projection_columns),
            )
        case malformed:
            raise ValueError(f"coefficient tables are malformed: {malformed!r}")
    expected_coordinates = (
        ((source_identity,),),
        tuple(
            (source_identity, family)
            for family in range(
                len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
            )
        ),
    )
    expected = (
        1,
        len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
        *expected_coordinates,
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
    )
    match binding == expected:
        case True:
            pass
        case False:
            raise ValueError("coefficient relation schema or coordinates shifted")
    match (
        len(population_coordinates) == population_count,
        tuple(population_columns) == PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
    ):
        case True, True:
            pass
        case malformed:
            raise ValueError(
                "coefficient population table schema shifted: "
                f"{malformed!r}"
            )
    retained_population_coordinates = []
    for coordinate in population_coordinates:
        match coordinate:
            case [
                retained_source_identity_value,
                statistical_class_id_value,
                resolution_band_id_value,
            ]:
                retained_source_identity = literal_integer(
                    retained_source_identity_value,
                    "coefficient-population source identity",
                )
                statistical_class_id = literal_integer(
                    statistical_class_id_value,
                    "coefficient statistical class",
                )
                resolution_band_id = literal_integer(
                    resolution_band_id_value,
                    "coefficient resolution band",
                )
                match retained_source_identity == source_identity:
                    case True:
                        retained_population_coordinates.append(
                            (statistical_class_id, resolution_band_id)
                        )
                    case False:
                        raise ValueError(
                            "coefficient population source identity shifted"
                        )
            case malformed:
                raise ValueError(
                    "coefficient population coordinate is malformed: "
                    f"{malformed!r}"
                )
    match len(retained_population_coordinates) == len(
        set(retained_population_coordinates)
    ):
        case True:
            pass
        case False:
            raise ValueError("coefficient population coordinates repeat")
    document_values = _metric_columns(
        document_columns,
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        1,
    )
    projection_values = _metric_columns(
        projection_columns,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
        len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
    )
    population_values = _metric_columns(
        population_columns,
        PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
        population_count,
    )
    document_rows = tuple(
        _count_value(value)
        for value in document_values[
            "selected_autoembedding_coefficient_rows"
        ]
    )
    document_scalars = tuple(
        _count_value(value)
        for value in document_values[
            "selected_autoembedding_coefficient_scalars"
        ]
    )
    projection_rows = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_coefficient_rows"
        ]
    )
    projection_scalars = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_coefficient_scalars"
        ]
    )
    out_of_bound = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_density_out_of_bound_scalars"
        ]
    )
    nonfinite = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_nonfinite_scalars"
        ]
    )
    population_rows = tuple(
        _count_value(value)
        for value in population_values[
            "selected_autoembedding_coefficient_rows"
        ]
    )
    population_scalars = tuple(
        _count_value(value)
        for value in population_values[
            "selected_autoembedding_coefficient_scalars"
        ]
    )
    population_sigmas = tuple(
        _metric_number(value)
        for value in population_values["population_root_mean_square"]
    )
    family_count = len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
    for document_ordinal, signal in enumerate(
        document_values[
            "selected_autoembedding_target_coefficient_rms_after_c_out"
        ]
    ):
        begin = document_ordinal * family_count
        end = begin + family_count
        family_rows = projection_rows[begin:end]
        family_scalars = projection_scalars[begin:end]
        document_nonempty = (
            sum(family_rows) > 0
            and sum(family_scalars) > 0
            and all(rows > 0 for rows in population_rows)
            and all(scalars > 0 for scalars in population_scalars)
            and all(
                math.isfinite(sigma) and sigma > 0.0
                for sigma in population_sigmas
            )
            and math.isfinite(signal)
            and signal > 0.0
        )
        document_empty = (
            sum(family_rows) == 0
            and sum(family_scalars) == 0
            and population_rows == ()
            and population_scalars == ()
            and population_sigmas == ()
            and math.isnan(signal)
        )
        match (
            document_rows[document_ordinal] == sum(family_rows),
            document_scalars[document_ordinal] == sum(family_scalars),
            document_rows[document_ordinal] == sum(population_rows),
            document_scalars[document_ordinal] == sum(population_scalars),
            document_nonempty or document_empty,
        ):
            case True, True, True, True, True:
                pass
            case malformed:
                raise ValueError(
                    "autoembedding document signal is incomplete: "
                    f"{malformed!r}"
                )
    return _RelationCoverage(
        projection_scalars,
        out_of_bound,
        nonfinite,
    )


def _count_tensor(value: object, shape: tuple[int, ...]) -> int:
    match shape:
        case ():
            match value:
                case bool():
                    pass
                case int() as count:
                    match count >= 0:
                        case True:
                            return count
                        case False:
                            pass
                case _:
                    pass
            raise ValueError(f"density bin is not a count: {value!r}")
        case (extent, *remaining):
            match value:
                case list() as values:
                    match len(values) == extent:
                        case True:
                            return sum(
                                _count_tensor(item, tuple(remaining))
                                for item in values
                            )
                        case False:
                            pass
                case _:
                    pass
            raise ValueError(f"density shape shifted at {shape!r}")


def _density(
    value: object,
    coverage: _RelationCoverage,
) -> None:
    match value:
        case {
            "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
            "coefficient_normalization": (
                auto_schema.PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW
            ),
            "projection_families": list() as families,
            "axis_order": list() as axes,
            "bin_count": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
            "minimum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
            "maximum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
            "counts": counts,
        }:
            binding = tuple(families), tuple(axes)
        case malformed:
            raise ValueError(f"density is malformed: {malformed!r}")
    expected = (
        PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
        (
            "projection_family",
            "normalized_target_bin",
            "normalized_output_bin",
        ),
    )
    match binding == expected:
        case True:
            _count_tensor(
                counts,
                (
                    len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                ),
            )
        case False:
            raise ValueError(f"density axes shifted: {binding!r}")
    family_count = len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
    for family_ordinal in range(family_count):
        in_bound = _count_tensor(
            counts[family_ordinal],
            (
                PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
            ),
        )
        retained = (
            in_bound
            + coverage.out_of_bound_scalars[family_ordinal]
            + coverage.nonfinite_scalars[family_ordinal]
        )
        match retained == coverage.selected_scalars[family_ordinal]:
            case True:
                pass
            case False:
                raise ValueError(
                    "density population does not equal selected scalars at "
                    f"projection family {family_ordinal!r}"
                )


def _member_coordinates(
    members: object,
    names: Sequence[str],
) -> tuple[_SourceCoordinate, ...]:
    retained_names = tuple(
        production_autoembedding_member_name(name) for name in names
    )
    match members:
        case Mapping() as retained:
            match set(retained) == set(retained_names):
                case True:
                    pass
                case False:
                    raise ValueError("member names shifted")
        case malformed:
            raise TypeError(f"members are malformed: {malformed!r}")
    coordinates = []
    for name in retained_names:
        match retained[name]:
            case {
                "source_case": str() as source_case,
                "source_identity": identity_value,
            }:
                coordinates.append(
                    _SourceCoordinate(
                        source_case,
                        literal_integer(identity_value, "member source identity"),
                    )
                )
            case malformed:
                raise ValueError(f"member {name!r} is malformed: {malformed!r}")
    return tuple(coordinates)


def _contract_member_coordinates(
    contract: Mapping[str, object],
    presentation_names: Sequence[str],
) -> tuple[tuple[str, ...], tuple[_SourceCoordinate, ...]]:
    match contract:
        case {"representatives": Mapping() as members}:
            pass
        case malformed:
            raise TypeError(
                "production autoembedding contract members are malformed: "
                f"{malformed!r}"
            )
    retained_names = tuple(
        production_autoembedding_member_name(name)
        for name in presentation_names
    )
    coordinates = []
    match set(members) == set(retained_names):
        case True:
            pass
        case False:
            raise ValueError("production autoembedding representative set shifted")
    for member_name in retained_names:
        match members[member_name]:
            case {
                "source_case": str() as source_case,
                "source_identity": source_identity_value,
            }:
                coordinates.append(
                    _SourceCoordinate(
                        source_case,
                        literal_integer(
                            source_identity_value,
                            "contract source identity",
                        ),
                    )
                )
            case malformed:
                raise TypeError(
                    "production autoembedding contract member is malformed: "
                    f"{malformed!r}"
                )
    return retained_names, tuple(coordinates)


def _checkpoint_bindings(
    records: object,
    expected: Sequence[ProductionAutoembeddingCheckpointBinding],
) -> None:
    match records:
        case list() as retained:
            match len(retained) == len(expected):
                case True:
                    pass
                case False:
                    raise ValueError("checkpoint input count shifted")
        case malformed:
            raise TypeError(f"checkpoint inputs are malformed: {malformed!r}")
    for record, checkpoint in zip(retained, expected, strict=True):
        match record:
            case {
                "checkpoint": str() as name,
                "path": str() as path,
                "size": size_value,
                "sha256": str() as sha256,
            }:
                binding = (
                    name,
                    _reference(path),
                    literal_integer(size_value, "checkpoint byte count"),
                    sha256,
                )
            case malformed:
                raise ValueError(f"checkpoint record is malformed: {malformed!r}")
        match binding == tuple(checkpoint):
            case True:
                pass
            case False:
                raise ValueError(f"checkpoint is not input-bound: {binding!r}")


def _training_point(value: object) -> _TrainingPoint:
    match value:
        case {
            "step": step_value,
            "training_seconds": seconds_value,
        }:
            step = literal_integer(step_value, "checkpoint training step")
            seconds = literal_real(
                seconds_value,
                "checkpoint training seconds",
            )
            match math.isfinite(seconds):
                case True:
                    return _TrainingPoint(step, seconds)
                case False:
                    pass
        case _:
            pass
    raise ValueError(f"training state is malformed: {value!r}")


def _checkpoint_observations(
    values: object,
    checkpoints: Sequence[ProductionAutoembeddingCheckpointBinding],
    source_coordinates: Mapping[str, _SourceCoordinate],
    policy: _PolicyCoordinate,
    source_artifact_paths: frozenset[Path],
    output_directory: Path,
) -> tuple[Path, ...]:
    match values:
        case list() as observations:
            match len(observations) == len(checkpoints):
                case True:
                    pass
                case False:
                    raise ValueError("observation count shifted")
        case malformed:
            raise TypeError(f"observations are malformed: {malformed!r}")
    preceding = None
    retained_receipt_paths = []
    for observation, checkpoint in zip(
        observations,
        checkpoints,
        strict=True,
    ):
        match observation:
            case {
                "checkpoint": str() as name,
                "checkpoint_sha256": str() as sha256,
                "training_state": state,
                "source_observations": Mapping() as source_observations,
            }:
                pass
            case malformed:
                raise ValueError(f"observation is malformed: {malformed!r}")
        point = _training_point(state)
        match (
            name == checkpoint.checkpoint,
            sha256 == checkpoint.sha256,
            checkpoint.checkpoint,
            preceding,
            point,
        ):
            case True, True, "initial", None, _TrainingPoint(0, 0.0):
                pass
            case (
                True,
                True,
                "middle" | "final",
                _TrainingPoint() as prior,
                _TrainingPoint() as current,
            ):
                match (
                    current.step > prior.step,
                    current.seconds > prior.seconds,
                ):
                    case True, True:
                        pass
                    case malformed:
                        raise ValueError(f"training order shifted: {malformed!r}")
            case malformed:
                raise ValueError(f"observation binding shifted: {malformed!r}")
        preceding = point
        match set(source_observations) == set(source_coordinates):
            case True:
                pass
            case False:
                raise ValueError("checkpoint source observation set shifted")
        for source_name, source_coordinate in source_coordinates.items():
            retained_source_name = production_autoembedding_member_name(
                source_name
            )
            evidence_schema = production_autoembedding_source_evidence_schema(
                source_coordinate.source_case
            )
            match source_observations[source_name]:
                case {
                    "serialized_coefficient_relation": relation,
                    "task_relation": task_relation,
                    "secondary_synthesis_relation": secondary_relation,
                    "artifacts": Mapping() as artifacts,
                    "density": density,
                }:
                    coverage = _coefficient_signal_relation(
                        relation,
                        source_coordinate.source_identity,
                    )
                    _density(density, coverage)
                case malformed:
                    raise ValueError(
                        "source autoembedding observation is malformed: "
                        f"{source_name!r}: {malformed!r}"
                    )
            _retained_metric_relation(
                task_relation,
                evidence_schema.task_relation,
                source_coordinate.source_identity,
                "task",
            )
            _retained_metric_relation(
                secondary_relation,
                evidence_schema.secondary_relation,
                source_coordinate.source_identity,
                "secondary synthesis",
            )
            artifact_receipt = task_basis_artifact_receipt(
                artifacts,
                output_directory / "artifacts",
            )
            receipt_paths = artifact_receipt.paths
            match (
                artifact_receipt.source_case == source_coordinate.source_case,
                artifact_receipt.artifact_case == evidence_schema.artifact_case,
                artifact_receipt.publication_case
                == "production_autoembedding",
                artifact_receipt.policy_name == policy.name,
                artifact_receipt.critical_epsilon == policy.critical_epsilon,
                artifact_receipt.child_logit_tail_mass
                == policy.child_logit_tail_mass,
                artifact_receipt.source_identities
                == (source_coordinate.source_identity,),
            ):
                case True, True, True, True, True, True, True:
                    pass
                case malformed:
                    raise ValueError(
                        "source artifact receipt is not source/policy bound: "
                        f"{source_name!r}: {malformed!r}"
                    )
            retained_receipt_paths.extend(receipt_paths)
            expected_prefix = (
                output_directory
                / "artifacts"
                / checkpoint.checkpoint
                / retained_source_name
            )
            match receipt_paths:
                case ():
                    raise ValueError(
                        "source artifact receipt contains no paths: "
                        f"{checkpoint.checkpoint!r}/{source_name!r}"
                    )
                case _:
                    pass
            match (
                all(
                    path.is_relative_to(expected_prefix)
                    for path in receipt_paths
                ),
                all(path in source_artifact_paths for path in receipt_paths),
                any(
                    path.is_relative_to(expected_prefix)
                    for path in source_artifact_paths
                ),
            ):
                case True, True, True:
                    pass
                case malformed:
                    raise ValueError(
                        "source artifact receipt is empty or unbound: "
                        f"{checkpoint.checkpoint!r}/{source_name!r}: "
                        f"{malformed!r}"
                    )
    retained_paths = tuple(retained_receipt_paths)
    match len(set(retained_paths)) == len(retained_paths):
        case True:
            return tuple(sorted(retained_paths))
        case False:
            raise ValueError(
                "one source artifact path has multiple checkpoint/member owners"
            )


def production_autoembedding_evidence_references(
    output_directory: Path,
    training_configuration: Path,
    training_contract_sha256: str,
    autoembedding_contract: Mapping[str, object],
    autoembedding_contract_sha256: str,
    member_names: Sequence[str],
    checkpoints: Sequence[ProductionAutoembeddingCheckpointBinding],
    repository_root: Path,
) -> tuple[ProductionAutoembeddingEvidenceReference, ...]:
    """Close one bounded four-source by three-checkpoint evidence pair."""

    output = repository_root / output_directory
    expected_names = (
        "artifacts",
        PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME,
        PRODUCTION_AUTOEMBEDDING_FIGURE_NAME,
    )
    match output.is_dir():
        case True:
            names = tuple(sorted(path.name for path in output.iterdir()))
        case False:
            raise FileNotFoundError(f"evidence directory is absent: {output}")
    match names == expected_names:
        case True:
            pass
        case False:
            raise ValueError(f"evidence directory contains {names!r}")
    manifest_reference = (
        output_directory / PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME
    )
    figure_reference = (
        output_directory / PRODUCTION_AUTOEMBEDDING_FIGURE_NAME
    )
    manifest_artifact = _artifact(
        repository_root / manifest_reference,
        16 * 1024 * 1024,
    )
    figure_artifact = _figure_artifact(repository_root / figure_reference)
    manifest = json.loads(
        (repository_root / manifest_reference).read_text(),
        object_pairs_hook=_unique_mapping,
    )
    match manifest:
        case {
            "schema": (
                format_schema.TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT
            ),
            "status": "complete",
            "training_configuration": str() as retained_configuration,
            "training_contract_sha256": str() as retained_contract,
            "production_autoembedding_contract": (
                Mapping() as retained_autoembedding_contract
            ),
            "production_autoembedding_contract_sha256": (
                str() as retained_autoembedding_digest
            ),
            "checkpoint_inputs": checkpoint_inputs,
            "shared_execution": Mapping() as shared,
            "member_names": list() as retained_names,
            "members": members,
            "checkpoint_observations": observations,
            "source_artifacts": source_artifact_records,
            "joint_figure": {
                "path": str() as figure_path,
                "size": figure_size_value,
                "sha256": str() as figure_sha256,
            },
        }:
            figure_size = literal_integer(
                figure_size_value,
                "production-autoembedding figure byte count",
            )
            identity = (
                _reference(retained_configuration),
                retained_contract,
                dict(retained_autoembedding_contract),
                retained_autoembedding_digest,
                tuple(retained_names),
            )
        case malformed:
            raise ValueError(f"manifest is malformed: {malformed!r}")
    expected_identity = (
        training_configuration,
        training_contract_sha256,
        dict(autoembedding_contract),
        autoembedding_contract_sha256,
        tuple(member_names),
    )
    binding = (
        identity == expected_identity,
        tuple(checkpoint.checkpoint for checkpoint in checkpoints)
        == CHECKPOINT_NAMES,
        len(tuple(member_names)) == 4,
        len({checkpoint.path for checkpoint in checkpoints}) == 3,
        len({checkpoint.sha256 for checkpoint in checkpoints}) == 3,
        production_autoembedding_contract_sha256(
            retained_autoembedding_contract
        )
        == retained_autoembedding_digest,
    )
    match binding:
        case True, True, True, True, True, True:
            pass
        case malformed:
            raise ValueError(f"manifest identity is unbound: {malformed!r}")
    match retained_autoembedding_contract:
        case {
            "policy_step": policy_step_value,
            "policy": {
                "name": str() as policy_name,
                "critical_epsilon": critical_epsilon_value,
                "child_logit_tail_mass": tail_mass_value,
            },
        }:
            policy_step = literal_integer(
                policy_step_value,
                "production-autoembedding policy step",
            )
            policy = _PolicyCoordinate(
                policy_name,
                literal_real(critical_epsilon_value, "critical epsilon"),
                literal_real(tail_mass_value, "child-logit tail mass"),
            )
        case malformed:
            raise ValueError(
                "production autoembedding policy step is malformed: "
                f"{malformed!r}"
            )
    expected_shared = {
        "document_relation": "PackedBasisRows",
        "source_execution": "separate_ragged_document_calls",
        "model_calls_per_checkpoint": 4,
        "input_relation": "training_policy_selected_coefficient_rows",
        "representative_policy_step": policy_step,
        "figure_order_semantics": "presentation_only",
        "production_function": (
            "src.dnn.modules.task_basis_operations."
            "production_autoembedding_evidence"
        ),
        "model_path": (
            "shared_encoder_basis_row_embedding_then_"
            "shared_decoder_basis_row_unembedding"
        ),
        "transformer_trunks": "omitted",
        "task_metric_application": (
            "conditioned_task_basis_metric_relation_on_same_post_c_out_rows"
        ),
        "source_interpretation": (
            "configured_source_owned_functional_on_same_post_c_out_rows"
        ),
        "artifact_rendering": "bounded_source_owned_evaluation_boundary",
    }
    match dict(shared) == expected_shared:
        case True:
            pass
        case False:
            raise ValueError(f"shared execution shifted: {shared!r}")
    contract_member_names, contract_source_coordinates = (
        _contract_member_coordinates(
            retained_autoembedding_contract,
            retained_names,
        )
    )
    contract_source_cases = frozenset(
        coordinate.source_case for coordinate in contract_source_coordinates
    )
    match (
        len(contract_source_coordinates),
        len(contract_source_cases),
        contract_source_cases == PRODUCTION_AUTOEMBEDDING_SOURCE_CASES,
    ):
        case 4, 4, True:
            pass
        case malformed:
            raise ValueError(
                "production autoembedding evidence does not contain exactly "
                f"one of each source case: {malformed!r}"
            )
    manifest_source_coordinates = _member_coordinates(
        members,
        contract_member_names,
    )
    match (
        tuple(member_names) == contract_member_names,
        tuple(retained_names) == contract_member_names,
        manifest_source_coordinates == contract_source_coordinates,
    ):
        case True, True, True:
            pass
        case malformed:
            raise ValueError(
                "retained member coordinates do not equal the observation "
                f"contract: {malformed!r}"
            )
    _checkpoint_bindings(checkpoint_inputs, checkpoints)
    source_artifacts = _source_artifact_references(
        source_artifact_records,
        output_directory,
        repository_root,
    )
    observed_artifact_paths = _checkpoint_observations(
        observations,
        checkpoints,
        {
            name: coordinate
            for name, coordinate in zip(
                contract_member_names,
                contract_source_coordinates,
                strict=True,
            )
        },
        policy,
        frozenset(artifact.path for artifact in source_artifacts),
        output_directory,
    )
    match observed_artifact_paths == tuple(
        sorted(artifact.path for artifact in source_artifacts)
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "source artifact inventory contains files absent from the "
                "source-owned receipts"
            )
    retained_figure = (
        _reference(figure_path),
        figure_size,
        figure_sha256,
    )
    expected_figure = (
        figure_reference,
        figure_artifact.size,
        figure_artifact.sha256,
    )
    match retained_figure == expected_figure:
        case True:
            pass
        case False:
            raise ValueError(f"figure is unbound: {retained_figure!r}")
    return (
        ProductionAutoembeddingEvidenceReference(
            manifest_reference,
            manifest_artifact.size,
            manifest_artifact.sha256,
        ),
        ProductionAutoembeddingEvidenceReference(
            figure_reference,
            figure_artifact.size,
            figure_artifact.sha256,
        ),
        *source_artifacts,
    )


__all__ = [
    "CHECKPOINT_NAMES",
    "PRODUCTION_AUTOEMBEDDING_FIGURE_NAME",
    "PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME",
    "PRODUCTION_AUTOEMBEDDING_SERIES_SCHEMA",
    "ProductionAutoembeddingCheckpointBinding",
    "ProductionAutoembeddingEvidenceReference",
    "production_autoembedding_evidence_references",
]
