"""Intercode V name for the approved one-token sparse vector bottleneck."""

from src.dnn.modules import IntercodeVCore


class IntercodeV(IntercodeVCore):
    """Stable codec name for the established packed-radial sparse VQ."""

    @property
    def components_per_token(self) -> int:
        return self.slots

    @property
    def component_entries(self) -> int:
        return self.vocabulary.row_radix

    def amplitudes(self):
        return self.vocabulary.amplitudes()

    def set_amplitudes_(self, amplitudes):
        self.vocabulary.set_amplitudes_(amplitudes)

    def initialize_rms_(self, vectors):
        self.conditioner.set_axis_scales_(vectors)
