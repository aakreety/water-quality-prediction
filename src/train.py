"""python -m src.train --data data/water_dataset.mat"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import FEATURE_SHORT_NAMES, build_row_datasets, load_water_mat
from .download_data import download
from .model import mean_feature_importance, save, train_row_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/water_dataset.mat")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    if not Path(args.data).exists():
        print(f"{args.data} not found, downloading it from the UCI repository")
        download(args.data)

    X_tr, X_te, Y_tr, Y_te, _ = load_water_mat(args.data)
    rows = build_row_datasets(X_tr, X_te, Y_tr, Y_te)
    print(f"{len(rows)} row models, {len(rows[0][0])} train / {len(rows[0][2])} test samples each")

    models, scalers, metrics = train_row_models(rows)
    save(models, scalers)

    r2 = np.array([m["r2"] for m in metrics])
    importance = mean_feature_importance(models)
    summary = {
        "mean_r2": float(r2.mean()),
        "median_r2": float(np.median(r2)),
        "best_row": int(r2.argmax()),
        "worst_row": int(r2.argmin()),
        "feature_importance": dict(sorted(zip(FEATURE_SHORT_NAMES, importance.round(4).tolist()),
                                          key=lambda kv: -kv[1])),
        "rows": metrics,
    }
    json.dump(summary, open(out / "metrics.json", "w"), indent=2)
    print(f"Mean R² = {summary['mean_r2']:.4f} | best row {summary['best_row']} | worst row {summary['worst_row']}")

    order = np.argsort(importance)
    plt.figure(figsize=(8, 5))
    plt.barh([FEATURE_SHORT_NAMES[i] for i in order], importance[order])
    plt.title("Mean feature importance across rows (target: median pH)")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=120)


if __name__ == "__main__":
    main()
