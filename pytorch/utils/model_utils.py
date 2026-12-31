"""PyTorch port of ``utils/model_utils.py`` plus a Keras-compatible
``Dense`` factory shared by every layer in the port."""

import torch
import torch.nn.functional as F

from model_utils.attentionLayers import Flatten


def keras_dense(in_features, out_features, bias=True):
    """``torch.nn.Linear`` initialised like ``keras.layers.Dense``.

    Keras uses a Glorot-uniform kernel and zero biases; ``torch.nn.Linear``
    defaults to a different scheme, so every dense layer in the port goes
    through this helper to keep the initial weight distribution identical.
    """
    layer = torch.nn.Linear(in_features, out_features, bias=bias)
    torch.nn.init.xavier_uniform_(layer.weight)
    if bias:
        torch.nn.init.zeros_(layer.bias)
    return layer


def apply_dropout(x, dropout, always):
    """Apply dropout following the original's gating rules.

    The original gates attention/FFN dropout with a *configuration* flag
    (``cfg.train``) rather than the Keras learning phase, so it stays active
    during validation and prediction. ``always=True`` reproduces that;
    ``always=False`` follows standard PyTorch semantics (``module.training``).
    """
    if always:
        return F.dropout(x, p=dropout.p, training=True)
    return dropout(x)


class DenseActivation(torch.nn.Module):
    """Flatten -> Dense(activation) -> Reconstruct.

    ``torch.nn.Linear`` already applies to the last axis of an input of any
    rank, so the flatten/reconstruct steps of the Keras version disappear.
    """

    def __init__(self, in_features, output_size, activation=None):
        super().__init__()
        self.output_size = output_size
        self.flatten = Flatten(1)
        self.linear = keras_dense(in_features, output_size)
        self.activation = activation

    def forward(self, inputs):
        x = self.linear(inputs)
        if self.activation == "relu":
            x = F.relu(x)
        elif self.activation is not None:
            raise ValueError("unsupported activation: %s" % self.activation)
        return x
