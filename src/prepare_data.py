
import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "patronus-ai/financebench/main/data/"
)

FILES = [
    "financebench_open_source.jsonl",
    "financebench_document_information.jsonl"
]


def download_data():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        path = RAW_DIR / filename

        if path.exists():
            print(f"{filename} already exists")
            continue

        response = requests.get(
            BASE_URL + filename, timeout=60
        )
        response.raise_for_status()

        path.write_bytes(response.content)
        print(f"Downloaded {filename}")


def inspect_data():
    df = pd.read_json(
        RAW_DIR / FILES[0], lines=True
    )

    print("\nDataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nQuestion types:")
    print(df["question_type"].value_counts())

    print("\nReasoning types:")
    print(df["question_reasoning"].value_counts())

    print("\nSample question:")
    print(df.iloc[0]["question"])

    print("\nCorrect answer:")
    print(df.iloc[0]["answer"])

    print("\nJustification:")
    print(df.iloc[0]["justification"])

    print("\nSupporting evidence:")
    print(df.iloc[0]["evidence"][0]["evidence_text"][:1000])


if __name__ == "__main__":
    download_data()
    inspect_data()
