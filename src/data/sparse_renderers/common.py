"""Counter-based draws shared by CPU sparse renderer references."""


_MASK = (1 << 64) - 1


def draw(identity: int, seed: int, stream: int) -> int:
    value = (identity ^ seed ^ (stream * 0xD1B54A32D192ED03)) & _MASK
    value = (value + 0x9E3779B97F4A7C15) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return (value ^ (value >> 31)) & _MASK


def uniform(identity: int, seed: int, stream: int) -> float:
    return (draw(identity, seed, stream) >> 40) * (1.0 / (1 << 24))


__all__ = ["draw", "uniform"]
