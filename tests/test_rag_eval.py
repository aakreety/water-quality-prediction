"""Retrieval evaluation: each question should retrieve its expected document in the top 3."""

from types import SimpleNamespace

import pytest

from src.rag.assistant import WaterQualityAssistant
from src.rag.index import KnowledgeIndex

EVAL_SET = [
    ("What pH range is recommended for drinking water?", "ph.md"),
    ("Why does pH go up during the day?", "ph.md"),
    ("At what dissolved oxygen level do fish get stressed?", "dissolved_oxygen.md"),
    ("How much oxygen can water hold at 20 degrees?", "dissolved_oxygen.md"),
    ("What does a sudden jump in conductivity mean?", "conductivity.md"),
    ("Why is conductivity reported at 25 °C?", "temperature.md"),
    ("What does road salt do to specific conductance?", "conductivity.md"),
    ("Which feature is most important for predicting median pH?", "project_model.md"),
    ("Can the model forecast pH for future days?", "project_model.md"),
    ("How does warm water affect aquatic organisms?", "temperature.md"),
    ("Why is DO max related to pH?", "dissolved_oxygen.md"),
    ("Is ammonia more toxic at high pH?", "ph.md"),
]


@pytest.fixture(scope="module")
def index():
    return KnowledgeIndex.from_folder()


def recall_at_k(index, k):
    hits = sum(expected in {c.source for c, _ in index.search(q, k)} for q, expected in EVAL_SET)
    return hits / len(EVAL_SET)


def test_recall_at_3(index):
    assert recall_at_k(index, 3) >= 0.9


def test_recall_at_1(index):
    assert recall_at_k(index, 1) >= 0.75


def test_out_of_domain_question_is_refused(index):
    result = WaterQualityAssistant(index=index).ask("Who won the football world cup?")
    assert result["sources"] == []


def test_offline_answer_cites_sources(index):
    result = WaterQualityAssistant(index=index).ask("What pH range is recommended for drinking water?")
    assert result["mode"] == "offline"
    assert "ph.md" in result["sources"]
    assert "6.5" in result["answer"]


def test_claude_call_gets_retrieved_context_and_prediction(index):
    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="pH is within the normal range [ph.md]")])

    client = SimpleNamespace(messages=FakeMessages())
    assistant = WaterQualityAssistant(index=index, client=client, model="test-model")
    result = assistant.ask("Is a pH of 7.9 normal for a river?", prediction="predicted median pH = 7.9")

    prompt = captured["messages"][0]["content"]
    assert "[ph.md]" in prompt and "[model] predicted median pH = 7.9" in prompt
    assert captured["model"] == "test-model"
    assert result["mode"] == "claude" and "ph.md" in result["sources"]
