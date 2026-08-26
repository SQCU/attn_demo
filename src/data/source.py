"""Opaque coefficient sample identities shared by source modules."""

from typing import NamedTuple


class CoefficientSampleKey(NamedTuple):
    """One source identity plus an optional admitted hierarchy frontier.

    The key remains opaque to the shared loader. Procedural image sources use
    the frontier to exclude shapes whose natural coefficient hierarchy has not
    entered the online resolution curriculum. Sources without a scale-depth
    policy continue to interpret only ``int(key)``.
    """

    identity: object
    maximum_scale_count: int | None = None

    def __int__(self) -> int:
        return int(self.identity)


def sample_maximum_scale_count(sample_key: object) -> int | None:
    """Read the generic coefficient-hierarchy frontier from a source key."""

    return (
        sample_key.maximum_scale_count
        if isinstance(sample_key, CoefficientSampleKey)
        else None
    )
