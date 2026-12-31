"""Training / evaluation loop replacing ``keras.Model.fit``, ``evaluate`` and
``predict`` for the PyTorch port.

What is kept identical to Keras:

* Optimisers and learning rates: ``RMSprop(lr=1e-3)`` for ``predict_type``
  ``'dx'`` and the multi-task variant, ``Adam(lr=1e-3)`` for ``'re'``; Keras
  defaults for the other hyper-parameters, including ``epsilon=1e-7`` (PyTorch
  defaults to 1e-8).
* Loss: ``binary_crossentropy`` on sigmoid outputs == ``BCEWithLogitsLoss``
  on logits, averaged over every (sample, label) element. Computing it from
  logits is the numerically stable form of the same quantity; the only
  difference is that Keras clips probabilities to [1e-7, 1 - 1e-7] first.
* ``shuffle=True`` for training batches each epoch, no shuffling of
  validation / test data, and the final partial batch is kept.
* The epoch ``loss`` is the sample-weighted mean of batch losses (Keras
  ``fit`` semantics), i.e. the mean per-sample loss.
* ``accuracy`` resolves the way Keras resolves the string ``'accuracy'`` from
  the output shape: one output unit -> binary accuracy at threshold 0.5;
  output width == label width -> categorical accuracy (argmax agreement).

What differs: ``model.eval()`` disables *all* dropout for validation and
prediction. The original keeps attention/FFN dropout active there (see
``--dropout_at_eval``).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def build_optimizer(model, predict_type, lr=0.001):
    if predict_type == "re":
        return torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)
    return torch.optim.RMSprop(model.parameters(), lr=lr, eps=1e-7)


class MultiTaskBCE(torch.nn.Module):
    """Keras: loss={'los_dx': 'binary_crossentropy', 'los_re': 'binary_crossentropy'},
    loss_weights={'los_dx': 1., 'los_re': 0.1}."""

    def __init__(self, weight_dx=1.0, weight_re=0.1):
        super().__init__()
        self.bce = torch.nn.BCEWithLogitsLoss()
        self.weight_dx = weight_dx
        self.weight_re = weight_re

    def forward(self, logits, labels_dx, labels_re):
        return self.weight_dx * self.bce(logits[0], labels_dx) + \
            self.weight_re * self.bce(logits[1], labels_re)


def build_loss(predict_type):
    if predict_type in ("dx", "re"):
        return torch.nn.BCEWithLogitsLoss()
    return MultiTaskBCE()


def _label_tensors(labels, predict_type, device):
    if predict_type in ("dx", "re"):
        return (torch.as_tensor(np.asarray(labels), dtype=torch.float32, device=device),)
    return (torch.as_tensor(np.asarray(labels[0]), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(labels[1]), dtype=torch.float32, device=device))


def make_loader(context_codes, intervals, labels, predict_type, batch_size, shuffle, device):
    """Eagerly moves the arrays to ``device`` (the dataset is a few hundred MB
    at most) and batches index tensors over them."""
    codes = torch.as_tensor(np.asarray(context_codes), dtype=torch.long, device=device)
    ints = torch.as_tensor(np.asarray(intervals), dtype=torch.long, device=device)
    label_tensors = _label_tensors(labels, predict_type, device)
    n = codes.shape[0]
    idx = torch.arange(n, device=device)
    return codes, ints, label_tensors, DataLoader(idx, batch_size=batch_size, shuffle=shuffle)


def accuracy_from_logits(logits, labels):
    """Per-sample accuracy averaged over the batch, following Keras."""
    if logits.shape[-1] == 1:
        # binary_accuracy: round(sigmoid(p)) == y  <=>  (logit > 0) == (y == 1)
        return ((logits > 0) == (labels > 0.5)).to(logits.dtype).flatten().mean()
    # categorical_accuracy: argmax(y_true) == argmax(y_pred)
    return (logits.argmax(dim=-1) == labels.argmax(dim=-1)).to(logits.dtype).mean()


def _loss_and_accuracy(model, loss_fn, logits, label_tensors, predict_type):
    if predict_type in ("dx", "re"):
        return loss_fn(logits, label_tensors[0]), accuracy_from_logits(logits, label_tensors[0])
    return loss_fn(logits, *label_tensors), torch.stack(
        [accuracy_from_logits(logits[i], label_tensors[i]) for i in range(2)]).mean()


def run_epoch(model, data, predict_type, loss_fn, optimizer=None):
    """One pass over ``data``. Returns (mean loss per sample, accuracy)."""
    codes, ints, label_tensors, loader = data
    total_loss = 0.0
    total_correct = 0.0
    n_samples = 0
    with torch.set_grad_enabled(optimizer is not None):
        for idx in loader:
            logits = model(codes[idx], ints[idx])
            loss, acc = _loss_and_accuracy(model, loss_fn, logits, label_tensors, predict_type)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            batch = idx.numel()
            total_loss += loss.item() * batch
            total_correct += acc.item() * batch
            n_samples += batch
    return total_loss / n_samples, total_correct / n_samples


def fit(model, train_data, val_data, predict_type, loss_fn, optimizer, cfg, log=None):
    """Mirror of ``model.fit(..., validation_data=...)``'s per-epoch report."""
    epochs = cfg.max_epoch
    history = []
    for epoch in range(epochs):
        model.train()
        loss, acc = run_epoch(model, train_data, predict_type, loss_fn, optimizer)
        line = "Epoch %d/%d - loss: %.4f - accuracy: %.4f" % (epoch + 1, epochs, loss, acc)
        entry = {"loss": loss, "accuracy": acc}
        if val_data is not None:
            model.eval()
            val_loss, val_acc = run_epoch(model, val_data, predict_type, loss_fn)
            line += " - val_loss: %.4f - val_accuracy: %.4f" % (val_loss, val_acc)
            entry.update({"val_loss": val_loss, "val_accuracy": val_acc})
        print(line)
        if log is not None:
            log.add(line, is_print=False)
        history.append(entry)
    return history


def evaluate(model, data, predict_type, loss_fn):
    """Mirror of ``model.evaluate(x, y)`` -> [loss, accuracy]."""
    model.eval()
    loss, acc = run_epoch(model, data, predict_type, loss_fn)
    return [loss, acc]


@torch.no_grad()
def predict_proba(model, data, cfg):
    """Mirror of ``model.predict(x)`` (sigmoid probabilities), as numpy."""
    model.eval()
    codes, ints, _, loader = data
    outputs = []
    for idx in loader:
        outputs.append(model.predict_proba(codes[idx], ints[idx]).cpu())
    multi_task = isinstance(outputs[0], tuple)
    if multi_task:
        return tuple(torch.cat([o[i] for o in outputs]).numpy() for i in range(2))
    return torch.cat(outputs).numpy()
