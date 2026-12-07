# Water Quality Prediction with ML and LLM Insights

[![tests](https://github.com/aakreety/water-quality-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/aakreety/water-quality-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)
![FAISS](https://img.shields.io/badge/retrieval-FAISS-informational)
![Claude](https://img.shields.io/badge/LLM-Claude%20API-8A2BE2)

Predicts the daily **median pH** of river water from 11 sensor measurements (conductivity,
pH range, dissolved oxygen and temperature) using row-wise **Random Forest** models. A **RAG
assistant** (FAISS retrieval + Claude API) explains the predictions and answers water quality
questions, with source citations.

## Results

**Prediction:** 37 Random Forest models (100 trees each), one per row of the dataset, with the
original train/test split.

| Metric | Value |
|---|---|
| Test R² (row 1, from the notebook run) | 0.865 |
| Mean / median R² across all 37 rows | run `python -m src.train`; written to `results/metrics.json` |

**Mean feature importance across the 37 trained models:**

![Feature importance](docs/feature_importance.png)

Daily maximum dissolved oxygen dominates. Photosynthesis raises both dissolved oxygen and pH
during the day, so a high afternoon DO peak goes together with a higher pH.

**RAG retrieval evaluation** (12 labeled questions, `tests/test_rag_eval.py`):

| Metric | Score |
|---|---|
| Recall@1 | 0.83 |
| Recall@3 | 1.00 |

## RAG assistant examples

Below are outputs in offline mode (no API key), which returns the retrieved passages. With
`ANTHROPIC_API_KEY` set, Claude writes the answer from the same passages.

```
$ python scripts/ask.py "Why is maximum dissolved oxygen the best predictor of pH?"
Photosynthesis adds oxygen during the day and respiration consumes it at night, so dissolved
oxygen typically peaks in the afternoon and is lowest before dawn. The same photosynthesis
removes carbon dioxide and raises pH, which is why daily maximum dissolved oxygen and pH are
often strongly related. [dissolved_oxygen.md] Across the row models, the maximum daily
dissolved oxygen is by far the most important feature for predicting median pH. [project_model.md]

Sources: dissolved_oxygen.md, project_model.md
```

```
$ python scripts/ask.py "What pH range is safe for drinking water?"
Most natural surface waters have a pH between about 6.5 and 8.5. The US EPA recommends a pH of
6.5 to 8.5 for drinking water (a secondary, non-enforceable standard). For freshwater aquatic
life, EPA criteria use a range of 6.5 to 9. [ph.md]

Sources: ph.md
```

Questions outside the knowledge base (for example "Who won the World Cup?") return no sources,
and the assistant says it doesn't know instead of guessing.

## How it works

```mermaid
flowchart LR
    S[Sensor data: 11 features] --> RF[Row-wise Random Forest]
    RF --> P[Predicted median pH]
    Q[User question] --> R[FAISS retrieval]
    KB[(Knowledge base: pH, DO, conductivity, temperature, model notes)] --> R
    R --> C[Claude API]
    P --> C
    C --> A[Answer with citations]
```

1. **Data**: `water_dataset.mat` has 423 training and 282 test samples. Each sample is a 37×11
   matrix of features plus 37 median-pH targets.
2. **Model**: for each of the 37 rows, a `StandardScaler` + `RandomForestRegressor` is
   trained and evaluated with R² and MSE.
3. **Knowledge base**: short markdown notes in `knowledge/`, split into sections.
4. **Retrieval**: TF-IDF vectors in a FAISS inner-product index (cosine similarity).
   Weak matches are filtered out.
5. **Generation**: Claude answers using only the retrieved context and the model output,
   and cites its sources.

## Usage

```bash
pip install -r requirements.txt

# 1. train (put water_dataset.mat in data/)
python -m src.train --data data/water_dataset.mat

# 2. ask questions
python scripts/ask.py "At what DO level do fish get stressed?"

# 3. use Claude for generated answers
export ANTHROPIC_API_KEY=...
python scripts/ask.py "Is a predicted pH of 8.9 a concern?"
```

The dataset and trained models are not committed: `data/` and `models/` are in `.gitignore`.

## Tests

```bash
pytest -q
```

- `tests/test_model.py`: data reshaping, training, feature importance and prediction, on
  synthetic data with the same shape as the real dataset
- `tests/test_rag_eval.py`: retrieval recall@1 and recall@3, out-of-domain refusal, offline
  citations, and a mocked Claude call that checks the prompt contains the retrieved context
  and the model prediction

## Structure

```
knowledge/   RAG knowledge base (markdown)
notebooks/   original exploration and training notebook
scripts/     ask.py command-line assistant
src/
  data.py    load .mat file, build per-row datasets
  model.py   train / save / load / predict
  train.py   training entry point, metrics and plots
  rag/
    index.py      chunking + FAISS index
    assistant.py  retrieval + Claude generation
tests/
```
