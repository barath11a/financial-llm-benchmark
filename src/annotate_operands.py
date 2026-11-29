
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/annotated_benchmark.jsonl"
)

OUTPUT_DIR = ROOT / "data/annotations"


def load_dataset():
    with open(DATA_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def export_questions():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = load_dataset()
    count = 0

    for record in records:
        if record["evaluation_type"] == "qualitative":
            continue

        question_id = record["financebench_id"]

        output_path = OUTPUT_DIR / f"{question_id}.txt"

        content = f"""
ID: {question_id}

COMPANY:
{record["company"]}

QUESTION:
{record["question"]}

EXPECTED ANSWER:
{record["answer"]}

JUSTIFICATION:
{record["justification"]}

FINANCIAL EVIDENCE:
{record["context"]}
"""

        output_path.write_text(
            content.strip(),
            encoding="utf-8"
        )

        count += 1

    print(f"Exported {count} numerical questions")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    export_questions()
