"""LangGraph agent: predict pH (if sensor values are given) -> retrieve -> answer."""

from typing import TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from .rag.assistant import WaterQualityAssistant


class AgentState(TypedDict, total=False):
    question: str
    location: int
    features: list[float]
    prediction: str
    answer: str
    sources: list[str]


def build_agent(assistant=None, models=None, scalers=None):
    assistant = assistant or WaterQualityAssistant()

    def predict(state):
        loc = state["location"]
        x = scalers[loc].transform(np.array([state["features"]]))
        ph = float(models[loc].predict(x)[0])
        return {"prediction": f"predicted median pH at location {loc} = {ph:.2f}"}

    def answer(state):
        result = assistant.ask(state["question"], prediction=state.get("prediction"))
        return {"answer": result["answer"], "sources": result["sources"]}

    def route(state):
        has_input = state.get("features") is not None and state.get("location") is not None
        return "predict" if has_input and models is not None else "answer"

    graph = StateGraph(AgentState)
    graph.add_node("predict", predict)
    graph.add_node("answer", answer)
    graph.set_conditional_entry_point(route, {"predict": "predict", "answer": "answer"})
    graph.add_edge("predict", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
