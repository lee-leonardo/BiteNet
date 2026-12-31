"""PyTorch port of the pieces of ``model_utils/attentionLayers.py`` that
``BiteNet/model_mh.py`` actually reaches: ``Flatten`` and
``exp_mask_for_high_rank``.

The remaining classes in the original file (FirstLevelSA, VisitSelfAttn*,
DirectionalVisitSelfAttnResnetLayer, ...) belong to the authors' earlier
ICDM'19 model and are not referenced by BiteNet, so they are not ported.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

VERY_BIG_NUMBER = 1e30
VERY_SMALL_NUMBER = 1e-30
VERY_POSITIVE_NUMBER = VERY_BIG_NUMBER
VERY_NEGATIVE_NUMBER = -VERY_BIG_NUMBER


def exp_mask_for_high_rank(val, val_mask):
    """Add a very negative number to masked positions.

    Args:
      val: float tensor [..., length, dim]
      val_mask: bool tensor [..., length]; True where the position is valid.

    Mirrors the TensorFlow helper exactly, including the finite constant
    (-1e30). Because the constant is finite, a row whose positions are *all*
    masked ends up with equal scores and therefore a uniform softmax; using
    ``-inf`` instead would produce NaNs and would not match the original.
    """
    val_mask = val_mask.unsqueeze(-1).to(val.dtype)
    return val + (1 - val_mask) * VERY_NEGATIVE_NUMBER


def mask_for_high_rank(val, val_mask):
    """Zero out masked positions. ``val_mask`` is True where valid."""
    val_mask = val_mask.unsqueeze(-1).to(val.dtype)
    return val * val_mask


class Flatten(torch.nn.Module):
    """Reshape to ``(product of leading dims, *kept trailing dims)``.

    The Keras version reads static shapes to build the target shape; in
    PyTorch the leading product can simply be ``-1`` because the kept
    dimensions are always static in BiteNet.
    """

    def __init__(self, keep):
        super().__init__()
        self.keep = keep

    def forward(self, inputs):
        kept = inputs.shape[inputs.dim() - self.keep:]
        return inputs.reshape(-1, *kept)
