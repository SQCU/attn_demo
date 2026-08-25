"""Small higher-order vocabulary for zero-copy representation changes.

The aliases describe relationships between functions, operands, caller-owned
arenas, and returned views.  They deliberately carry no lifecycle methods or
nominal implementation identity: construction binds a function to operands,
and application destructures that product exactly once.
"""

from collections.abc import Callable


type Producer[Operands, Arena] = Callable[[Operands, Arena], None]
type BoundProducer[Operands, Arena] = tuple[
    Producer[Operands, Arena],
    Operands,
]

type Measure[Input, Operands, Output] = Callable[[Input, Operands], Output]
type BoundMeasure[Input, Operands, Output] = tuple[
    Measure[Input, Operands, Output],
    Operands,
]

type Predicate[Input, Operands, Arena, Output] = Callable[
    [Input, Operands, Arena],
    Output,
]
type BoundPredicate[Input, Operands, Arena, Output] = tuple[
    Predicate[Input, Operands, Arena, Output],
    Operands,
]

type StatefulStep[State, Input, Output] = Callable[
    [State, Input],
    tuple[State, Output],
]


def produce[Operands, Arena](
    operation: BoundProducer[Operands, Arena],
    arena: Arena,
) -> None:
    """Apply one bound producer to caller-owned storage."""

    match operation:
        case function, operands:
            function(operands, arena)


def measure[Input, Operands, Output](
    operation: BoundMeasure[Input, Operands, Output],
    value: Input,
) -> Output:
    """Apply one bound measure without changing its input relation."""

    match operation:
        case function, operands:
            return function(value, operands)


def predicate[Input, Operands, Arena, Output](
    operation: BoundPredicate[Input, Operands, Arena, Output],
    value: Input,
    arena: Arena,
) -> Output:
    """Apply one bound predicate into caller-owned publication storage."""

    match operation:
        case function, operands:
            return function(value, operands, arena)


def select[Input, MeasureOperands, Measurement, PredicateOperands, Arena, Output](
    value: Input,
    measurement: BoundMeasure[Input, MeasureOperands, Measurement],
    selection: BoundPredicate[
        Measurement,
        PredicateOperands,
        Arena,
        Output,
    ],
    arena: Arena,
) -> Output:
    """Evaluate the literal ``predicate(measure(value), operands)`` relation."""

    return predicate(selection, measure(measurement, value), arena)


def select_double_buffer[Value](
    slot: int,
    buffers: tuple[Value, Value],
) -> Value:
    """Destructure the physical two-slot relation at its sole owner."""

    match slot, buffers:
        case 0, (current, _):
            return current
        case 1, (_, current):
            return current
        case _:
            raise IndexError(slot)


__all__ = [
    "BoundMeasure",
    "BoundPredicate",
    "BoundProducer",
    "Measure",
    "Predicate",
    "Producer",
    "StatefulStep",
    "measure",
    "predicate",
    "produce",
    "select",
    "select_double_buffer",
]
