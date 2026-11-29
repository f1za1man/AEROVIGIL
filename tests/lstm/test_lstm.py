"""Module 07 tests: the LSTM models (autoencoder and supervised), shared by v2.

The v2 sequences, evaluation and CUSUM are tested in tests/lstm_v2.
"""

import numpy as np
import torch

from aerovigil.lstm.models import build_model, fit, predict

K = 6


# ---------------------------------------------------------------- models
def test_model_shapes_and_scores():
    X = np.random.default_rng(0).normal(size=(30, 20, K)).astype(np.float32)
    ae = build_model("ae", K, {"hidden": 8, "layers": 2, "latent": 4, "dropout": 0.1})
    assert ae(torch.from_numpy(X)).shape == X.shape
    s, fe = predict("ae", ae, X)
    assert (
        s.shape == (30,)
        and fe.shape == (30, K)
        and np.allclose(s, fe.mean(axis=1), atol=1e-6)
    )
    clf = build_model("clf", K, {"hidden": 8, "layers": 1, "dropout": 0.1})
    s2, none = predict("clf", clf, X)
    assert s2.shape == (30,) and none is None


def _normal_and_attack(n=300, shift=3.0, seed=0):
    rng = np.random.default_rng(seed)
    normal = rng.normal(0, 1, (n, 20, K)).astype(np.float32)
    attack = rng.normal(0, 1, (n, 20, K)).astype(np.float32)
    attack[:, :, 2] += shift
    return normal, attack


def test_autoencoder_trained_on_normal_flags_a_shifted_feature():
    normal, attack = _normal_and_attack()
    p = {"hidden": 16, "layers": 1, "latent": 8, "dropout": 0.0, "lr": 0.003}
    model = build_model("ae", K, p, seed=0)
    model, h = fit("ae", model, normal[:200], None, normal[200:], None, p, 0, 25, 6)
    assert h["val"][h["best_epoch"]] <= h["val"][0]
    s_n, _ = predict("ae", model, normal[200:])
    s_a, fe = predict("ae", model, attack)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(np.r_[np.zeros(len(s_n)), np.ones(len(s_a))], np.r_[s_n, s_a])
    assert auc > 0.95
    assert (
        int(np.argmax(fe.mean(axis=0))) == 2
    )  # the per-feature error points at the shifted feature


def test_classifier_learns_the_attack_and_training_is_deterministic():
    normal, attack = _normal_and_attack(seed=1)
    X = np.concatenate([normal, attack])
    y = np.r_[np.zeros(len(normal)), np.ones(len(attack))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(X))
    X, y = X[perm], y[perm]
    p = {"hidden": 16, "layers": 1, "dropout": 0.0, "lr": 0.01}

    def run():
        m = build_model("clf", K, p, seed=3)
        m, _ = fit("clf", m, X[:400], y[:400], X[400:], y[400:], p, 3, 40, 10)
        return predict("clf", m, X[400:])[0]

    a, b = run(), run()
    assert np.allclose(a, b, atol=1e-6)
    assert ((a > 0) == (y[400:] == 1)).mean() > 0.9
