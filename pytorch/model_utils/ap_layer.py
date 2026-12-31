"""Implementation of masked self-attention pooling (PyTorch port)."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

from utils.model_utils import DenseActivation
from model_utils.attentionLayers import exp_mask_for_high_rank


class AttentionPooling(torch.nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.dense = DenseActivation(embedding_size, embedding_size, activation="relu")
        self.linear = DenseActivation(embedding_size, embedding_size)

    def forward(self, inputs):
        tensor, mask = inputs  # [N, L, D], [N, L] (bool)
        x = self.dense(tensor)
        x = self.linear(x)
        x = exp_mask_for_high_rank(x, mask)

        # Softmax over the *sequence* axis, independently for every feature
        # (multi-dimensional attention). This is not a scalar attention
        # weight per position; keep dim=1 to stay faithful.
        soft = torch.softmax(x, dim=1)
        attn_output = torch.sum(soft * tensor, dim=1)  # [N, D]

        return attn_output
