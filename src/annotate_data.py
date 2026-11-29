
import pandas as pd
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT_PATH = DATA_DIR / "benchmark.jsonl"
OUTPUT_PATH = DATA_DIR / "annotated_benchmark.jsonl"


def parse_answer(answer):
    answer = str(answer).strip()

    pattern = r"^[+-]?\$?-?\d[\d,]*(?:\.\d+)?%?$"

    if not re.fullmatch(pattern, answer):
        return None, None

    if "%" in answer:
        unit = "percent"
    elif "$" in answer:
        unit = "currency"
    else:
        unit = "number"

    value = float(
        answer.replace("$", "")
        .replace("%", "")
        .replace(",", "")
    )

    return value, unit


def annotate_dataset():
    df = pd.read_json(INPUT_PATH, lines=True)
    records = []

    for _, row in df.iterrows():
        record = row.to_dict()

        value, unit = parse_answer(row["answer"])

        record["expected_value"] = value
        record["expected_unit"] = unit

        if value is None:
            record["evaluation_type"] = "qualitative"
        elif row["question_reasoning"] == "Numerical reasoning":
            record["evaluation_type"] = "calculation"
        else:
            record["evaluation_type"] = "extraction"

        record["expected_operands"] = []
        record["expected_formula"] = None
        record["annotation_verified"] = False

        records.append(record)

    annotated = pd.DataFrame(records)

    annotated.to_json(
        OUTPUT_PATH,
        orient="records",
        lines=True,
        force_ascii=False
    )

    print("Annotation dataset created")
    print("\nEvaluation categories:")
    print(annotated["evaluation_type"].value_counts())

    print("\nAnswer units:")
    print(annotated["expected_unit"].value_counts())

    print("\nTotal questions:", len(annotated))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    annotate_dataset()
