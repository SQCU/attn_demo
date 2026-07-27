# IMPORTED by entry.py, and it hardcodes the thing the whole project is about.
import torch


class Quantizer(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        # this 32 is the bug the ban exists for: it is the token floor, written into a
        # module, where it silently decided that no image could be cheaper than 32 tokens.
        self.slots = 32
        self.book = torch.nn.Parameter(torch.empty(512, 64))

    def forward(self, x):
        return x.softmax(dim=-1)
