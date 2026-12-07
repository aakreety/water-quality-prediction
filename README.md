# Water Quality Prediction with ML and LLM Insights

[![tests](https://github.com/aakreety/water-quality-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/aakreety/water-quality-prediction/actions/workflows/tests.yml)

Predicts the median pH of river water from sensor readings (conductivity, pH, dissolved oxygen,
temperature) with Random Forest, and explains the result through a LangGraph RAG agent built on FAISS and the Claude API.

![Feature importance](docs/feature_importance.png)

Dissolved oxygen (max) is by far the strongest predictor. Photosynthesis raises oxygen and pH
together during the day.

## Results
- 37 Random Forest models, one per location. Test R² = 0.865 (location 1).
- RAG retrieval evaluation on 12 labeled questions: recall@1 = 0.83, recall@3 = 1.00

## How it works
`/ask` → LangGraph agent → **predict** (if sensor values are sent) → **retrieve** (FAISS) → **answer** (Claude, with sources)

## Run
```bash
pip install -r requirements.txt
python -m src.train --data data/water_dataset.mat   # dataset not included
uvicorn src.api:app --reload                        # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Is this pH safe?", "location": 3, "features": [0.2,0.8,0.1,0.2,0.6,0.8,0.7,0.7,0.3,0.3,0.3]}'
```

Set `ANTHROPIC_API_KEY` to get answers from Claude. Without it, the API returns the retrieved passages.

## Tests
`pytest -q` runs the model tests, the RAG retrieval evaluation and the API tests.

**Stack:** Python, scikit-learn, FAISS, LangGraph, Claude API, FastAPI, pytest
