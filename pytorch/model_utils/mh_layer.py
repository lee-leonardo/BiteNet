from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

from utils.model_utils import keras_dense, apply_dropout


class MultiHeadAttention(torch.nn.Module):
    """Masked multi-head self-attention, ported 1:1 from the Keras layer.

    Fidelity notes (these are properties of the *original* code, kept on
    purpose so that the port can serve as a reproduction reference):

    * The padding masks are *derived from the projected values*: a key is
      considered padding when ``K`` is an all-zero vector, and a query when
      ``Q`` is all zero. Because the projections have no bias, this is
      equivalent to the true padding mask as long as the input at padding
      positions is exactly zero, which holds at initialisation but not
      necessarily once the LayerNorm / Dense biases of earlier layers have
      moved away from zero during training.
    * Padding keys receive a finite ``-2**32 + 1`` and direction-masked
      positions receive an additive ``-10000.0``. Neither is ``-inf``.
    * ``direction``: ``'diag'``    -> attend to every position except self,
                   ``'forward'``  -> query i attends to keys j < i,
                   ``'backward'`` -> query i attends to keys j > i.
    """

    def __init__(self, direction, dropout, num_units, num_heads=10,
                 dropout_at_eval=False):
        super().__init__()
        if num_units % num_heads != 0:
            raise ValueError(
                "embedding_size (%d) must be divisible by num_heads (%d); "
                "the README's 128 with the default --num_heads 5 does not "
                "divide evenly" % (num_units, num_heads))
        self.num_heads = num_heads
        self.direction = direction
        self.dropout = torch.nn.Dropout(dropout)
        self.dropout_at_eval = dropout_at_eval
        self.num_units = num_units
        self.q_linear = keras_dense(num_units, num_units, bias=False)
        self.k_linear = keras_dense(num_units, num_units, bias=False)
        self.v_linear = keras_dense(num_units, num_units, bias=False)

    def forward(self, x, mask):
        # because of self-attention, queries and keys is equal to inputs
        input_tensor, input_mask = x, mask  # [N, L, d], [N, L] (bool)

        n, length, d = input_tensor.shape
        heads = self.num_heads
        depth = d // heads

        # Linear projections, then split into heads: [heads, N, L, d/heads]
        Q = self.q_linear(input_tensor).view(n, length, heads, depth).permute(2, 0, 1, 3)
        K = self.k_linear(input_tensor).view(n, length, heads, depth).permute(2, 0, 1, 3)
        V = self.v_linear(input_tensor).view(n, length, heads, depth).permute(2, 0, 1, 3)

        # Multiplication and scale: [heads, N, L_q, L_k]
        outputs = torch.matmul(Q, K.transpose(-1, -2))
        outputs = outputs / (depth ** 0.5)

        # Key Masking: a key is padding when its projected vector is all zero.
        key_masks = torch.sign(K.abs().sum(dim=-1))  # [heads, N, L_k]
        outputs = outputs.masked_fill(key_masks.unsqueeze(2) == 0, -2 ** 32 + 1)

        # Directional (causal) mask with an additive finite penalty.
        index = torch.arange(length, device=outputs.device)
        if self.direction == "diag":
            attention_mask = index.unsqueeze(1) != index.unsqueeze(0)  # i != j
        elif self.direction == "forward":
            attention_mask = index.unsqueeze(1) > index.unsqueeze(0)   # i > j
        else:
            attention_mask = index.unsqueeze(0) > index.unsqueeze(1)   # j > i
        adder = (1.0 - attention_mask.to(outputs.dtype)) * -10000.0
        outputs = outputs + adder

        # softmax
        outputs = torch.softmax(outputs, dim=-1)

        # Query Masking: zero the rows of padding queries.
        query_masks = torch.sign(Q.abs().sum(dim=-1))  # [heads, N, L_q]
        outputs = outputs * query_masks.unsqueeze(-1)

        # Dropouts (inverted dropout, as tf.nn.dropout)
        outputs = apply_dropout(outputs, self.dropout, self.dropout_at_eval)

        # Weighted sum
        outputs = torch.matmul(outputs, V)  # [heads, N, L_q, d/heads]

        # Restore shape: [N, L_q, d]
        outputs = outputs.permute(1, 2, 0, 3).reshape(n, length, d)

        # input padding
        val_mask = input_mask.unsqueeze(-1).to(outputs.dtype)
        outputs = outputs * val_mask
        return outputs
