import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def train_row_models(row_datasets, n_estimators=100, random_state=42):
    """Train a separate scaler + Random Forest for each row. Returns models, scalers, per-row metrics."""
    models, scalers, metrics = [], [], []
    for row_idx, (X_train, y_train, X_test, y_test) in enumerate(row_datasets):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        rf.fit(X_train_scaled, y_train)
        y_pred = rf.predict(X_test_scaled)

        models.append(rf)
        scalers.append(scaler)
        metrics.append({
            "row": row_idx,
            "mse": float(mean_squared_error(y_test, y_pred)),
            "r2": float(r2_score(y_test, y_pred)),
        })
    return models, scalers, metrics


def save(models, scalers, path="models/water_quality_row_models.joblib"):
    joblib.dump({"models": models, "scalers": scalers}, path)


def load(path="models/water_quality_row_models.joblib"):
    bundle = joblib.load(path)
    return bundle["models"], bundle["scalers"]


def predict_with_row_models(new_data, models, scalers):
    """new_data: (1, n_samples) array of (37, 11) matrices -> predictions of shape (n_samples, 37)."""
    n_samples = new_data.shape[1]
    n_rows = new_data[0, 0].shape[0]
    predictions = np.zeros((n_samples, n_rows))
    for row_idx in range(n_rows):
        feats = np.stack([new_data[0, s][row_idx, :] for s in range(n_samples)])
        predictions[:, row_idx] = models[row_idx].predict(scalers[row_idx].transform(feats))
    return predictions


def mean_feature_importance(models):
    return np.mean([m.feature_importances_ for m in models], axis=0)
