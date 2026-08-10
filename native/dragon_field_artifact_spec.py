"""Stable identity shared by Dragon field artifact builders and consumers."""


DRAGON_FIELD_ARTIFACT_FORMAT = "attn-demo-dragon-field-v1"
DRAGON_FIELD_DESCRIPTOR_WIDTH = 16


def dragon_field_artifact_key(
    *,
    mesh_pool_size: int,
    mesh_seed: int,
    crinkle_resolution: int,
    dtype: str,
) -> str:
    """Return the stable source-configuration identity key."""

    return (
        f"pool{mesh_pool_size}-seed{mesh_seed}-"
        f"crinkle{crinkle_resolution}-{dtype}"
    )


__all__ = [
    "DRAGON_FIELD_ARTIFACT_FORMAT",
    "DRAGON_FIELD_DESCRIPTOR_WIDTH",
    "dragon_field_artifact_key",
]
