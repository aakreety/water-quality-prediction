"""python scripts/ask.py "Why does dissolved oxygen affect pH?" """

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.assistant import WaterQualityAssistant  # noqa: E402

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What pH range is safe for drinking water?"
    result = WaterQualityAssistant().ask(question)
    print(result["answer"])
    print("\nSources:", ", ".join(result["sources"]))
