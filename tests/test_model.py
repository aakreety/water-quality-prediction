"""Model tests on synthetic data shaped like water_dataset.mat."""

import numpy as np

from src.data import build_row_datasets
from src.model import mean_feature_importance, predict_with_row_models, train_row_models

N_ROWS, N_FEATURES = 5, 11


def fake_mat(n_samples, rng):
    """pH depends mostly on feature 5 (DO max), like in the real data."""
    X = np.empty((1, n_samples), dtype=object)
    Y = np.empty((N_ROWS, n_samples))
    for s in range(n_samples):
        m = rng.random((N_ROWS, N_FEATURES))
        X[0, s] = m
        Y[:, s] = 0.6 * m[:, 5] + 0.05 * m[:, 1] + 0.02 * rng.normal(size=N_ROWS)
    return X, Y


def setup_models():
    rng = np.random.default_rng(0)
    X_tr, Y_tr = fake_mat(200, rng)
    X_te, Y_te = fake_mat(80, rng)
    rows = build_row_datasets(X_tr, X_te, Y_tr, Y_te)
    return rows, X_te, *train_row_models(rows, n_estimators=50)


def test_row_dataset_shapes():
    rows, *_ = setup_models()
    X_train, y_train, X_test, y_test = rows[0]
    assert len(rows) == N_ROWS
    assert X_train.shape == (200, N_FEATURES) and y_train.shape == (200,)
    assert X_test.shape == (80, N_FEATURES) and y_test.shape == (80,)


def test_models_learn_the_signal():
    _, _, _, _, metrics = setup_models()
    assert min(m["r2"] for m in metrics) > 0.8


def test_feature_importance_finds_do_max():
    _, _, models, _, _ = setup_models()
    assert int(np.argmax(mean_feature_importance(models))) == 5


def test_predict_shape_matches_notebook_function():
    _, X_te, models, scalers, _ = setup_models()
    preds = predict_with_row_models(X_te[:, :5], models, scalers)
    assert preds.shape == (5, N_ROWS)
