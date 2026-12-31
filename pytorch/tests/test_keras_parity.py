"""Numerical parity between the ORIGINAL TensorFlow/Keras BiteNet and the
PyTorch port: same weights, same inputs, compare logits.

Requires ``tensorflow`` and ``tf-keras`` in the environment; otherwise the
whole module is skipped. The original sources are copied to a temporary
directory because its ``utils/configs.py`` creates ``outputs/`` folders three
directories above itself on import.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorflow")

PORT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINAL_DIR = os.path.dirname(PORT_DIR)  # the checkout that contains pytorch/
VARIANTS = [
    # (predict_type, pos_encoding, version, num_hidden_layers, perturb)
    ("dx", None, "original", 1, False),
    ("re", "encoding", "original", 1, False),
    ("re", "embedding", "original", 1, False),
    ("re", "None", "original", 1, False),
    ("dx", "encoding", "latest", 2, False),
    ("both", "encoding", "original", 1, False),
    # weights moved away from initialisation: exercises the value-derived masks
    ("dx", "encoding", "original", 1, True),
    ("re", "embedding", "original", 2, True),
    ("re", "None", "latest", 2, True),
    ("both", "encoding", "original", 2, True),
]


def _run_keras_reference(tmp_path, predict_type, pos_encoding, version, layers, perturb):
    src = tmp_path / "a" / "b" / "BiteNet"
    shutil.copytree(ORIGINAL_DIR, src, ignore=shutil.ignore_patterns(
        ".git", "pytorch", ".venv", "outputs", "logs", "__pycache__", "ontologies"))
    out = tmp_path / ("ref_%s.npz" % "_".join(str(v) for v in (predict_type, pos_encoding, version, layers, perturb)))
    argv = [sys.executable, os.path.join(PORT_DIR, "tests", "_keras_reference.py"),
            "--predict_type", predict_type, "--version", version,
            "--num_hidden_layers", str(layers), "--embedding_size", "20", "--num_heads", "4",
            "--train", "False", "--gpu", "0", "--valid_visits", "6"]
    if pos_encoding is not None:
        argv += ["--pos_encoding", pos_encoding]
    env = dict(os.environ, TF_USE_LEGACY_KERAS="1", PYTHONPATH=str(src),
               PARITY_OUT=str(out), PARITY_PERTURB="1" if perturb else "0")
    proc = subprocess.run(argv, cwd=str(src), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("keras reference failed:\n%s\n%s" % (proc.stdout[-3000:], proc.stderr[-3000:]))
    return np.load(out, allow_pickle=False)


def _build_port(predict_type, pos_encoding, version, layers):
    from BiteNet.model_mh import BiteNet
    model = BiteNet(n_intervals=60, vocabulary_size=37, digit3_size=9,
                    pos_encoding=pos_encoding if pos_encoding is not None else "encoding",
                    embedding_size=20, num_hidden_layers=layers, predict_type=predict_type,
                    version=version, num_heads=4, dropout=0.1)
    model.eval()
    return model


@pytest.mark.parametrize("predict_type,pos_encoding,version,layers,perturb", VARIANTS)
def test_logits_match_keras(tmp_path, predict_type, pos_encoding, version, layers, perturb):
    ref = _run_keras_reference(tmp_path, predict_type, pos_encoding, version, layers, perturb)

    model = _build_port(predict_type, pos_encoding, version, layers)
    weights = {k: torch.from_numpy(np.asarray(ref[k])) for k in ref.files
               if k not in ("codes", "ints", "probs", "probs_dx", "probs_re", "logits", "logits_dx", "logits_re",
                            "inv_timescales")
               and ref[k].size > 0}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    # only the two sinusoidal buffers may be absent from the Keras dump
    assert unexpected == []
    assert all(k.endswith("inv_timescales") for k in missing), missing
    assert np.allclose(model.position_encoding.inv_timescales.numpy(), ref["inv_timescales"], rtol=1e-6, atol=0)

    with torch.no_grad():
        logits = model(torch.from_numpy(ref["codes"].astype(np.int64)),
                       torch.from_numpy(ref["ints"].astype(np.int64)))
    if predict_type == "both":
        ours = [logits[0].numpy(), logits[1].numpy()]
        theirs = [ref["logits_dx"], ref["logits_re"]]
    else:
        ours, theirs = [logits.numpy()], [ref["logits"]]

    for ours_i, theirs_i in zip(ours, theirs):
        max_abs = float(np.max(np.abs(ours_i - theirs_i)))
        scale = float(np.max(np.abs(theirs_i)))
        assert max_abs <= 1e-4 * max(1.0, scale), "max |logit diff| = %.3g (scale %.3g)" % (max_abs, scale)

    probs = model.predict_proba(torch.from_numpy(ref["codes"].astype(np.int64)),
                                torch.from_numpy(ref["ints"].astype(np.int64)))
    probs = [p.numpy() for p in probs] if isinstance(probs, tuple) else [probs.numpy()]
    ref_probs = [ref["probs_dx"], ref["probs_re"]] if predict_type == "both" else [ref["probs"]]
    for p, ref_p in zip(probs, ref_probs):
        # |dsigmoid| <= 1/4, so tie the probability tolerance to the logit tolerance.
        # (TF's own reductions are not bit-reproducible across processes; observed
        # run-to-run probability noise ~1e-5, while the port's gap is ~6e-7.)
        prob_tol = 0.25 * 1e-4 * max(1.0, max(float(np.max(np.abs(t))) for t in theirs))
        assert np.max(np.abs(p - ref_p)) <= prob_tol, "max |prob diff| = %.3g" % np.max(np.abs(p - ref_p))
