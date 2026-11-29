
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "benchmark.jsonl"

df = pd.read_json(DATA_PATH, lines=True)

for i, row in df.iterrows():
    print("=" * 80)
    print(f"Question {i + 1}")
    print("ID:", row["financebench_id"])
    print("Company:", row["company"])
    print("Reasoning:", row["question_reasoning"])
    print("Question:", row["question"])
    print("Answer:", row["answer"])
    print("Justification:", row["justification"])
    print()
