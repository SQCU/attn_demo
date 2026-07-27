# a helper inside the linted tree. no literal of any kind, and the commentary that would
# have been a docstring is a comment instead -- which is the whole ergonomic claim.
import torch


def residual_subtract(a, b):
    # elementwise; the shapes are the caller's problem and the spec's business
    return a - b


def attend(q, k, v, axis):
    # `axis` arrives from the spec. writing dim=-1 here would be a numeric literal and
    # would also be an undeclared assumption about the layout.
    w = torch.softmax(q @ k.transpose(axis, axis), dim=axis)
    return w @ v
