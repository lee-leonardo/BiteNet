"""Build the ORIGINAL (TensorFlow/Keras) BiteNet, run it on random inputs and
dump weights, inputs and outputs to an .npz whose weight keys are the PyTorch
port's ``state_dict`` keys (Dense kernels transposed).

This runs only in a subprocess started by ``test_keras_parity.py`` with
``cwd`` / ``PYTHONPATH`` pointing at a *copy* of the original sources and
``TF_USE_LEGACY_KERAS=1`` so that ``tf.keras`` is Keras 2, matching the
code's era. Configuration flags for the original are passed on the command
line exactly as a user would pass them; the output path and the
"perturb weights" switch travel via environment variables so that the
original ``argparse`` does not see them.
"""

import os
import sys
import types

import numpy as np

OUT = os.environ["PARITY_OUT"]
PERTURB = os.environ.get("PARITY_PERTURB", "0") == "1"

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402  (tf_keras through TF_USE_LEGACY_KERAS)

from utils.configs import cfg  # noqa: E402
from BiteNet.model_mh import BiteNet as KerasBiteNet  # noqa: E402
from model_utils import common_layer as k_common  # noqa: E402
from model_utils import ap_layer as k_ap  # noqa: E402

assert not cfg.train, "run with --train False so the original disables attention/FFN dropout"

rng = np.random.default_rng(int(os.environ.get("PARITY_SEED", "0")))
tf.random.set_seed(0)

B, V, C = 4, cfg.valid_visits, 5  # the Keras Input has static shape (valid_visits, max_len_visit)
D = cfg.embedding_size
VOCAB, D3, N_INTERVALS = 37, 9, 60
dataset = types.SimpleNamespace(
    days_size=N_INTERVALS, max_len_visit=C,
    dictionary={str(i): i for i in range(VOCAB)},
    dictionary_3digit={str(i): i for i in range(D3)})

obj = KerasBiteNet(dataset)
obj.build_network()
km = obj.model

if PERTURB:
    # Move every weight away from its initial value (a stand-in for a
    # partially trained model). This matters because several masks in the
    # original are *derived* from values being exactly zero, which only
    # holds at initialisation.
    for w in km.weights:
        w.assign(w.numpy() + rng.normal(0.0, 0.3, size=w.shape).astype(np.float32))

# ---- random, realistically padded inputs -------------------------------------
codes = np.zeros((B, V, C), np.int32)
ints = np.zeros((B, V), np.int32)
for b in range(B):
    n_visits = int(rng.integers(1, V + 1))
    for v in range(n_visits):
        n_codes = int(rng.integers(1, C + 1))
        codes[b, v, :n_codes] = rng.integers(1, VOCAB, size=n_codes)
        ints[b, v] = int(rng.integers(1, N_INTERVALS))

probs = km.predict([codes, ints], batch_size=B)

# pre-sigmoid logits: output of the ReLU dense (Dropout is identity in predict)
# pushed through the final Dense without its activation.
dense_layers = [l for l in km.layers if isinstance(l, keras.layers.Dense)]
relu_dense = dense_layers[0]
s = keras.Model(km.inputs, relu_dense.output).predict([codes, ints], batch_size=B)


def pre_logits(dense):
    return s @ dense.kernel.numpy() + dense.bias.numpy()


# ---- export weights with the port's state_dict keys ---------------------------
W = {}
W["embedding.shared_weights"] = obj.embedding.shared_weights.numpy()
W["interval_embedding.shared_weights"] = (
    obj.interval_embedding.shared_weights.numpy()
    if hasattr(obj.interval_embedding, "shared_weights") else np.zeros((0, 0), np.float32))


def export_encoder(prefix, es):
    for i, (mha_wrap, ffn_wrap) in enumerate(es.layers):
        p = "%s.layers.%d" % (prefix, i)
        W[p + ".0.layer_norm.weight"] = mha_wrap.layer_norm.scale.numpy()
        W[p + ".0.layer_norm.bias"] = mha_wrap.layer_norm.bias.numpy()
        for name in ("q", "k", "v"):
            W["%s.0.layer.%s_linear.weight" % (p, name)] = getattr(mha_wrap.layer, name + "_linear").kernel.numpy().T
        W[p + ".1.layer_norm.weight"] = ffn_wrap.layer_norm.scale.numpy()
        W[p + ".1.layer_norm.bias"] = ffn_wrap.layer_norm.bias.numpy()
        W[p + ".1.layer.filter_dense_layer.weight"] = ffn_wrap.layer.filter_dense_layer.kernel.numpy().T
        W[p + ".1.layer.filter_dense_layer.bias"] = ffn_wrap.layer.filter_dense_layer.bias.numpy()
        W[p + ".1.layer.output_dense_layer.weight"] = ffn_wrap.layer.output_dense_layer.kernel.numpy().T
        W[p + ".1.layer.output_dense_layer.bias"] = ffn_wrap.layer.output_dense_layer.bias.numpy()
    if es.output_normalization is not None and hasattr(es.output_normalization, "scale"):
        W[prefix + ".output_normalization.weight"] = es.output_normalization.scale.numpy()
        W[prefix + ".output_normalization.bias"] = es.output_normalization.bias.numpy()


encoders = {l.name: l for l in km.layers if isinstance(l, k_common.EncoderStack)}
export_encoder("vanilla_encoder", encoders["Vanilla_encoder"])
export_encoder("forward_encoder", encoders["forward_encoder"])
export_encoder("backward_encoder", encoders["backward_encoder"])


def export_pool(prefix, layer_name):
    layer = km.get_layer(layer_name)
    assert isinstance(layer, k_ap.AttentionPooling)
    W[prefix + ".dense.linear.weight"] = layer.dense.linear.kernel.numpy().T
    W[prefix + ".dense.linear.bias"] = layer.dense.linear.bias.numpy()
    W[prefix + ".linear.linear.weight"] = layer.linear.linear.kernel.numpy().T
    W[prefix + ".linear.linear.bias"] = layer.linear.linear.bias.numpy()


export_pool("intra_attn_pool", "intra_attn_pool")
export_pool("forward_attn_pool", "forward_attn_pool")
export_pool("backward_attn_pool", "backward_attn_pool")

W["dense.weight"] = relu_dense.kernel.numpy().T
W["dense.bias"] = relu_dense.bias.numpy()

extra = {}
if cfg.predict_type == "dx":
    W["logits_dx.weight"] = dense_layers[1].kernel.numpy().T
    W["logits_dx.bias"] = dense_layers[1].bias.numpy()
    extra["logits"] = pre_logits(dense_layers[1])
elif cfg.predict_type == "re":
    W["logits_re.weight"] = dense_layers[1].kernel.numpy().T
    W["logits_re.bias"] = dense_layers[1].bias.numpy()
    extra["logits"] = pre_logits(dense_layers[1])
else:
    W["logits_dx.weight"] = dense_layers[1].kernel.numpy().T
    W["logits_dx.bias"] = dense_layers[1].bias.numpy()
    W["logits_re.weight"] = dense_layers[2].kernel.numpy().T
    W["logits_re.bias"] = dense_layers[2].bias.numpy()
    extra["logits_dx"] = pre_logits(dense_layers[1])
    extra["logits_re"] = pre_logits(dense_layers[2])

# the sinusoidal table of PositionEncoding, computed with TF ops like the original
num_timescales = D // 2
log_inc = (np.log(1.0e4 / 1.0) / (float(num_timescales) - 1))
extra["inv_timescales"] = (1.0 * tf.exp(tf.cast(tf.range(num_timescales), tf.float32) * -log_inc)).numpy()

if isinstance(probs, list):  # multi-task: one [N, d3] and one [N, 1] array
    extra["probs_dx"], extra["probs_re"] = probs[0], probs[1]
    probs = None
np.savez(OUT, codes=codes, ints=ints, probs=probs, **extra, **W)
print("keras reference written to", OUT)
