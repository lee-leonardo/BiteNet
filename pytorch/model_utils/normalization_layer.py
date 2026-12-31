from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch


class LayerNormalization(torch.nn.LayerNorm):
    """Applies layer normalization exactly like the original Keras layer.

    The original normalizes over the last axis with a biased variance and
    ``epsilon=1e-6``, with a learnable scale (init 1) and bias (init 0).
    ``torch.nn.LayerNorm`` computes the same quantity with the same default
    initialisation, so only the epsilon has to be changed.
    """

    def __init__(self, hidden_size):
        super().__init__(normalized_shape=hidden_size, eps=1e-6)
