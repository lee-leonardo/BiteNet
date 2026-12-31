from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn.functional as F

from utils.model_utils import keras_dense, apply_dropout


class FeedForwardNetwork(torch.nn.Module):
    """Fully connected feed-forward network (2 layers, ReLU in between)."""

    def __init__(self, hidden_size, filter_size, relu_dropout,
                 dropout_at_eval=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.filter_size = filter_size
        self.relu_dropout = torch.nn.Dropout(relu_dropout)
        self.dropout_at_eval = dropout_at_eval

        self.filter_dense_layer = keras_dense(hidden_size, filter_size)
        self.output_dense_layer = keras_dense(filter_size, hidden_size)

    def forward(self, x, mask=None):
        """Return outputs of the feedforward network.

        Args:
          x: tensor with shape [batch_size, length, hidden_size]
          mask: accepted for interface parity with MultiHeadAttention; the
            original receives it too but its padding is commented out.

        Returns:
          Output of the feedforward network.
          tensor with shape [batch_size, length, hidden_size]
        """
        output = F.relu(self.filter_dense_layer(x))
        output = apply_dropout(output, self.relu_dropout, self.dropout_at_eval)
        output = self.output_dense_layer(output)
        return output
