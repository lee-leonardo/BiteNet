from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

from model_utils.normalization_layer import LayerNormalization
from model_utils.mh_layer import MultiHeadAttention
from model_utils.ffn_layer import FeedForwardNetwork
from model_utils.attentionLayers import (
    exp_mask_for_high_rank, mask_for_high_rank, Flatten)

VERY_BIG_NUMBER = 1e30
VERY_SMALL_NUMBER = 1e-30
VERY_POSITIVE_NUMBER = VERY_BIG_NUMBER
VERY_NEGATIVE_NUMBER = -VERY_BIG_NUMBER

__all__ = ["PrePostProcessingWrapper", "EncoderStack",
           "exp_mask_for_high_rank", "mask_for_high_rank", "Flatten"]


class PrePostProcessingWrapper(torch.nn.Module):
    """Wrapper class that applies layer pre-processing and post-processing."""

    def __init__(self, layer, version, embedding_size):
        super().__init__()
        self.layer = layer
        self.version = version
        self.layer_norm = LayerNormalization(embedding_size)

    def forward(self, x, mask):
        """Calls wrapped layer with same parameters."""
        if self.version == "latest":
            # Preprocessing: apply layer normalization
            y = self.layer_norm(x)
            # Get layer output
            y = self.layer(x=y, mask=mask)
            # Postprocessing: residual connection
            return x + y
        else:
            # Get layer output
            y = self.layer(x=x, mask=mask)
            # Postprocessing: residual connection and layer normalization
            return self.layer_norm(x + y)


class EncoderStack(torch.nn.Module):
    """Transformer encoder stack.

    The encoder stack is made up of N identical layers. Each layer is composed
    of the sublayers:
    1. Masked encoder layer
    2. Feedforward network (which is 2 fully-connected layers)
    """

    def __init__(self, params, version, embedding_size, dropout_at_eval=False):
        super().__init__()
        self.version = version
        self.embedding_size = embedding_size
        # Create final layer normalization layer. Keras builds it lazily, so
        # it only holds parameters when the 'latest' (pre-norm) version is used.
        self.output_normalization = (
            LayerNormalization(embedding_size) if self.version == "latest" else None)
        layers = []
        for _ in range(params["num_hidden_layers"]):
            # Create sublayers for each layer.
            masked_encoder_layer = MultiHeadAttention(
                params["direction"], params["dropout"], self.embedding_size,
                params["num_heads"], dropout_at_eval)
            feed_forward_network = FeedForwardNetwork(
                params["hidden_size"], params["filter_size"],
                params["dropout"], dropout_at_eval)
            layers.append(torch.nn.ModuleList([
                PrePostProcessingWrapper(masked_encoder_layer, self.version,
                                         embedding_size),
                PrePostProcessingWrapper(feed_forward_network, self.version,
                                         embedding_size),
            ]))
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, inputs):
        encoder_inputs, input_mask = inputs
        """Return the output of the encoder layer stacks.

        Args:
          encoder_inputs: tensor with shape [batch_size, number_visits, number_codes, hidden_size]
          input_mask: mask for the encoder self-attention layer.
            [batch_size, number_visits, number_codes]

        Returns:
          Output of encoder layer stack.
          float32 tensor with shape [batch_size, inumber_visits, number_codes, hidden_size]
        """
        for layer in self.layers:
            # Run inputs through the sublayers.
            masked_encoder_layer = layer[0]
            feed_forward_network = layer[1]

            encoder_inputs = masked_encoder_layer(encoder_inputs, input_mask)
            encoder_inputs = feed_forward_network(encoder_inputs, input_mask)

        if self.version == "latest":
            return self.output_normalization(encoder_inputs)
        return encoder_inputs
