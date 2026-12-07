import numpy as np
import scipy.io

FEATURE_SHORT_NAMES = [
    "Conductivity (Max)",
    "pH (Max)",
    "pH (Min)",
    "Conductivity (Min)",
    "Conductivity (Mean)",
    "DO (Max)",
    "DO (Mean)",
    "DO (Min)",
    "Temp (Mean)",
    "Temp (Min)",
    "Temp (Max)",
]
TARGET_NAME = "pH, water, unfiltered, field, standard units (Median)"


def load_water_mat(path="data/water_dataset.mat"):
    """X_tr / X_te are (1, n_samples) arrays of (37, 11) matrices; Y_tr / Y_te are (37, n_samples)."""
    mat = scipy.io.loadmat(path)
    feature_names = [str(f[0]) for f in mat["features"][0]]
    return mat["X_tr"], mat["X_te"], mat["Y_tr"], mat["Y_te"], feature_names


def stack_row(X, row_idx):
    """All samples for one row -> (n_samples, 11)."""
    return np.stack([X[0, s][row_idx, :] for s in range(X.shape[1])]).astype(float)


def build_row_datasets(X_tr, X_te, Y_tr, Y_te):
    """One (X_train, y_train, X_test, y_test) tuple per row, keeping the original train/test split."""
    n_rows = X_tr[0, 0].shape[0]
    return [
        (stack_row(X_tr, r), Y_tr[r].astype(float), stack_row(X_te, r), Y_te[r].astype(float))
        for r in range(n_rows)
    ]
