#!/bin/sh
# Container entrypoint: train the models on first start (downloads the dataset if needed), then serve the API.
set -e
if [ ! -f models/water_quality_row_models.joblib ]; then
  echo "No trained models found: downloading the dataset and training (about a minute)..."
  python -m src.train || echo "Training failed; the API will still answer questions, but not predictions."
fi
exec uvicorn src.api:app --host 0.0.0.0 --port 8000
