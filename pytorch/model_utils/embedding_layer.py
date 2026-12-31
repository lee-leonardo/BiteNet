from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn.functional as F


class EmbeddingSharedWeights(torch.nn.Module):
    """Calculates input embeddings (PyTorch port of the Keras layer)."""

    def __init__(self, vocab_size, hidden_size):
        """Specify characteristic parameters of embedding layer.

        Args:
          vocab_size: Number of tokens in the embedding.
          hidden_size: Dimensionality of the embedding.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        # tf.random_normal_initializer(0.0, hidden_size ** -0.5)
        self.shared_weights = torch.nn.Parameter(
            torch.empty(vocab_size, hidden_size))
        torch.nn.init.normal_(self.shared_weights, mean=0.0,
                              std=hidden_size ** -0.5)

    def forward(self, x):
        """Get token embeddings of x.

        Args:
          x: integer tensor with shape [batch_size, n_visits, n_codes]
        Returns:
          embeddings: float32 tensor with shape [batch_size, n_visits, n_codes, embedding_size]
        """
        # Create binary mask of size [batch_size, n_visits, n_codes]
        mask = (x != 0).to(self.shared_weights.dtype)

        embeddings = F.embedding(x, self.shared_weights)
        embeddings = embeddings * mask.unsqueeze(-1)

        # Scale embedding by the sqrt of the hidden size
        embeddings = embeddings * self.hidden_size ** 0.5

        return embeddings
