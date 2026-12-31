"""PyTorch port of ``BiteNet/model_mh.py`` (BiteNet, Bai et al., ICDM 2020).

The forward pass reproduces the Keras model numerically. Differences that
are deliberate and *not* numerical are documented in ``pytorch/README.md``;
the one structural difference is that ``forward`` returns **logits** (the
Keras model applies a sigmoid inside the graph). Use ``predict_proba`` for
probabilities, and ``BCEWithLogitsLoss`` for training.
"""

import torch
import torch.nn.functional as F

from model_utils import ap_layer, embedding_layer
from model_utils import position_encoding_layer as pos_layer
from model_utils import common_layer
from utils.model_utils import keras_dense


class BiteNet(torch.nn.Module):

    def __init__(self, n_intervals, vocabulary_size, digit3_size,
                 pos_encoding="encoding", embedding_size=128,
                 num_hidden_layers=1, predict_type="dx", version="original",
                 num_heads=5, dropout=0.1, dropout_at_eval=False):
        super().__init__()

        # ------ start ------
        self.dropout_rate = dropout
        self.n_intervals = n_intervals
        self.vocabulary_size = vocabulary_size
        self.digit3_size = digit3_size
        self.pos_encoding = pos_encoding
        self.embedding_size = embedding_size
        self.num_hidden_layers = num_hidden_layers
        self.predict_type = predict_type
        self.version = version

        self.embedding = embedding_layer.EmbeddingSharedWeights(
            self.vocabulary_size, self.embedding_size)
        # Keras builds this layer lazily, so it only has parameters when the
        # 'embedding' strategy is selected; mirror that to keep the parameter
        # count identical in every mode.
        self.interval_embedding = (
            embedding_layer.EmbeddingSharedWeights(self.n_intervals, self.embedding_size)
            if self.pos_encoding == "embedding" else None)

        self.params = dict()
        self.params["hidden_size"] = self.embedding_size
        self.params["filter_size"] = self.embedding_size
        self.params["dropout"] = self.dropout_rate
        self.params["allow_ffn_pad"] = False
        self.params["num_hidden_layers"] = self.num_hidden_layers
        self.params["is_scale"] = False
        self.params["num_heads"] = num_heads

        def encoder_stack(direction):
            params = dict(self.params, direction=direction)
            return common_layer.EncoderStack(
                params, self.version, self.embedding_size, dropout_at_eval)

        # Vanilla (intra-visit) encoder over codes + attention pooling
        self.vanilla_encoder = encoder_stack("diag")
        self.intra_attn_pool = ap_layer.AttentionPooling(self.embedding_size)

        # interval encoding
        self.position_encoding = pos_layer.PositionEncoding(self.embedding_size, True)
        self.zero_position_encoding = pos_layer.PositionEncoding(self.embedding_size, False)

        # inter-visit encoders
        self.forward_encoder = encoder_stack("forward")
        self.forward_attn_pool = ap_layer.AttentionPooling(self.embedding_size)
        self.backward_encoder = encoder_stack("backward")
        self.backward_attn_pool = ap_layer.AttentionPooling(self.embedding_size)

        # feed forward network with one layer (2 * embedding_size -> embedding_size, relu)
        self.dense = keras_dense(2 * self.embedding_size, self.embedding_size)
        self.dropout = torch.nn.Dropout(self.dropout_rate)

        if self.predict_type == "dx":
            self.logits_dx = keras_dense(self.embedding_size, self.digit3_size)
        elif self.predict_type == "re":
            self.logits_re = keras_dense(self.embedding_size, 1)
        else:
            # multiple tasks (Keras output names: 'los_dx', 'los_re')
            self.logits_dx = keras_dense(self.embedding_size, self.digit3_size)
            self.logits_re = keras_dense(self.embedding_size, 1)

    @classmethod
    def from_dataset(cls, dataset, cfg):
        """Build from a dataset and a config, mirroring ``BiteNet(dataset)``."""
        return cls(
            n_intervals=dataset.days_size,
            vocabulary_size=len(dataset.dictionary),
            digit3_size=len(dataset.dictionary_3digit),
            pos_encoding=cfg.pos_encoding,
            embedding_size=cfg.embedding_size,
            num_hidden_layers=cfg.num_hidden_layers,
            predict_type=cfg.predict_type,
            version=cfg.version,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            dropout_at_eval=cfg.dropout_at_eval,
        )

    def forward(self, code_inputs, interval_inputs):
        """Args:
          code_inputs: integer tensor [batch_size, n_visits, n_codes]
          interval_inputs: integer tensor [batch_size, n_visits]
        Returns:
          logits [batch_size, digit3_size] for 'dx', [batch_size, 1] for 're',
          or a tuple of both for the multi-task variant.
        """
        batch_size, n_visits, n_codes = code_inputs.shape
        embedding_size = self.embedding_size

        # tensor with shape [batch_size, n_visits, n_codes]
        inputs_mask = code_inputs != 0
        # tensor with shape [batch_size, n_visits]
        visit_mask = code_inputs.sum(dim=-1) != 0

        # embed inputs, tensor with shape [batch_size, n_visits, n_codes, embedding_size]
        e = self.embedding(code_inputs)
        # input tensor, reshape 4 dimension to 3: [batch_size * n_visits, n_codes, embedding_size]
        e = e.reshape(batch_size * n_visits, n_codes, embedding_size)
        # input mask, reshape 3 dimension to 2
        e_mask = inputs_mask.reshape(batch_size * n_visits, n_codes)

        # Vanilla Encoder
        h = self.vanilla_encoder((e, e_mask))
        # Attention pooling: [batch_size * n_visits, embedding_size]
        v = self.intra_attn_pool((h, e_mask))
        # visit embedding, reshape 2 dimension to 3
        v = v.reshape(batch_size, n_visits, embedding_size)

        # -------------- interval encoding ------------------
        # NB: the original compares against the *string* 'None'. With the
        # flag omitted, cfg.pos_encoding is the Python value None, which
        # falls through to sinusoidal encoding. Kept identical here.
        if self.pos_encoding == "None":
            e_p = self.zero_position_encoding(interval_inputs)
        else:
            if self.pos_encoding == "embedding":
                # position embedding strategy
                e_p = self.interval_embedding(interval_inputs)
            else:
                # position encoding strategy
                e_p = self.position_encoding(interval_inputs)
        v = e_p + v

        # forward mask in interVisit self-attention
        o_fw = self.forward_encoder((v, visit_mask))
        u_fw = self.forward_attn_pool((o_fw, visit_mask))

        # backward mask in interVisit self-attention
        o_bw = self.backward_encoder((v, visit_mask))
        u_bw = self.backward_attn_pool((o_bw, visit_mask))

        # concatenate outputs of forward and backward
        u_bi = torch.cat([u_fw, u_bw], dim=-1)

        # feed forward network with two layers (embedding_size, embedding_size)
        s = F.relu(self.dense(u_bi))

        if self.predict_type == "dx":
            s = self.dropout(s)
            logits = self.logits_dx(s)
        elif self.predict_type == "re":
            s = self.dropout(s)
            logits = self.logits_re(s)
        else:
            s = self.dropout(s)
            logits = (self.logits_dx(s), self.logits_re(s))

        return logits

    @torch.no_grad()
    def predict_proba(self, code_inputs, interval_inputs):
        """Sigmoid probabilities, i.e. the output of the Keras model."""
        logits = self.forward(code_inputs, interval_inputs)
        if isinstance(logits, tuple):
            return tuple(torch.sigmoid(x) for x in logits)
        return torch.sigmoid(logits)
