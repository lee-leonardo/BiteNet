# BiteNet — PyTorch / Polars reference port

A numerically faithful port of the TensorFlow/Keras BiteNet implementation in
this repository (Bai, Zhang, Shan, Xing, ICDM 2020) to **PyTorch**, and of its
pandas I/O to **Polars**. The original code is unchanged; the port lives in
`pytorch/` with a mirrored layout so each module can be diffed against its
Keras counterpart. Intended use: a reproduction reference for comparing
against an independent implementation.

## Layout (original → port)

| Original (TensorFlow / pandas)         | Port (`pytorch/`)                          |
|-----------------------------------------|--------------------------------------------|
| `BiteNet/model_mh.py`                   | `BiteNet/model_mh.py` (`nn.Module`)        |
| `model_utils/{embedding,position_encoding,mh,ffn,normalization,common,ap}_layer.py`, `attentionLayers.py` | same names (only the layers BiteNet reaches) |
| `utils/model_utils.py`                  | `utils/model_utils.py` (+ Keras-style Dense init) |
| `utils/configs.py`, `record_log.py`, `evaluation.py`, `icd9.py`, `icd9_ontology.py` | same (config injected; `read_csv` → Polars) |
| `dataset/dataset.py`, `dataset_full.py` | same (framework-free; behaviour preserved) |
| `dataset/data_preparation.py`           | Polars (`partition_by` instead of per-row masks) |
| `train/BiteNet_mh_{DX,RE}.py`           | same, backed by `train/trainer.py` (replaces `keras.Model.fit`) |
| `tests/`                                | Keras-vs-port parity test                  |

Not ported: the unused legacy layers in `attentionLayers.py`, `rnn_layer.py`
and `common_model.py` (from the authors' ICDM'19 model; not referenced by
BiteNet).

## Setup and run

```sh
python -m venv .venv && source .venv/bin/activate
pip install torch polars numpy scikit-learn          # + tensorflow tf-keras pytest for tests/
cd pytorch
python -m train.BiteNet_mh_RE --predict_type re  --pos_encoding encoding \
    --num_hidden_layers 1 --embedding_size 128 --num_heads 4 --valid_visits 10 \
    --max_epoch 5 --train_batch_size 32 --only_dx_flag False --visit_threshold 2 --min_cut_freq 5
python -m train.BiteNet_mh_DX --predict_type dx  ...   # same flags
```

Expects `<data_root>/dataset/processed/patients_mimic3_full.json` (from
`dataset/data_preparation.py`) and the ICD-9/CCS files in
`<data_root>/utils/ontologies/`. `--data_root` defaults to the directory that
contains `pytorch/` (this checkout). Note `embedding_size` must be divisible by
`num_heads` (the default 5 does not divide 128).

Run the parity test from the repository root:

```sh
TF_USE_LEGACY_KERAS=1 python -m pytest pytorch/tests -q
```

## Validation status

* **Keras parity (`tests/test_keras_parity.py`)** — the original Keras model
  (Keras 2 via `tf-keras`) and the port are given identical weights and
  inputs; 10 configurations (dx / readmission / multi-task; sinusoidal,
  learned and no interval encoding; post- and pre-norm; 1 and 2 layers; at
  initialisation and with perturbed weights). Max logit difference ≤ 3.7e-6,
  relative ≤ 5.7e-7 (float32 round-off).
* **Not yet run**: pandas-vs-Polars parity of `data_preparation.py` /
  `icd9_ontology.py`, and an end-to-end training smoke test (requires the
  processed MIMIC-III / CMS patient file).

## Deliberate differences from the original

* `BiteNet.forward` returns **logits**; training uses `BCEWithLogitsLoss`
  (the stable form of the original's sigmoid + `binary_crossentropy`) and
  `predict_proba()` returns probabilities.
* `model.eval()` disables all dropout. The original keeps attention/FFN
  dropout on during validation and prediction because it gates them on
  `cfg.train` rather than the Keras learning phase; `--dropout_at_eval True`
  reproduces that behaviour.
* Optimizers use Keras defaults (`RMSprop` for `dx`, `Adam` for `re`, both
  `lr=1e-3`, `eps=1e-7`). A seed (`--seed 42`) is set; the original sets none.
* `--data_root` replaces the original's path logic, which resolves data and
  ontology files three directories *above* the repository.
* Keras resolves the metric string `'accuracy'` from the output shape: binary
  accuracy for readmission, but **categorical (argmax) accuracy** for the
  multi-label diagnosis task. The port mirrors this.

## Original behaviours preserved on purpose (candidates for correction)

These are properties of the original model that the port reproduces exactly;
they are worth knowing when comparing against another implementation.

1. Attention padding masks are *derived from projected values* (`K`/`Q` being
   all-zero), which only equals the true padding mask while biases are zero.
   After training starts, padding positions can leak into attention as keys.
2. Directional masking adds a finite `-10000`. A row with no allowed keys
   (the first visit in the forward encoder, the last in the backward encoder)
   therefore gets an *unmasked* softmax after shift invariance.
3. Attention pooling softmaxes over the sequence axis per feature dimension
   (multi-dimensional attention), and a fully padded visit pools to a uniform
   average.
4. Omitting `--pos_encoding` yields sinusoidal encoding (the code compares
   against the string `'None'`).
