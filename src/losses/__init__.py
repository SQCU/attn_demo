"""Standalone objective functions shared by training protocols."""

from .epsilon_successor import (
    EpsilonSuccessorLosses,
    epsilon_successor_losses,
)


__all__ = [
    "EpsilonSuccessorLosses",
    "epsilon_successor_losses",
]
