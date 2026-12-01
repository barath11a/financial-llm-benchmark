"""
run_one.py

Run ONE benchmark question through a local model and compare with the
annotated ground truth.

Usage (from project root):
    python run_one.py                          # qwen3:4b, thinking off, record 0
    python run_one.py --model llama3.1:8b
    python run_one.py --model qwen3:4b --think on
    python run_one.py --index 5
"""

import argparse
import json

from src.model import LocalLLM
from src.prompts import SYSTEM_PROMPT, build_prompt, parse_response

DATA_PATH = "data/processed/annotated_benchmark_completed.jsonl"


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--think", choices=["on", "off", "default"], default="off",
                    help="Only affects thinking models such as Qwen3")
    ap.add_argument("--num_ctx", type=int, default=16384)
    args = ap.parse_args()

    think = {"on": True, "off": False, "default": None}[args.think]
    # Llama/Gemma reject the think field, so only send it for Qwen3
    if "qwen3" not in args.model:
        think = None

    rec = load_records(DATA_PATH)[args.index]
    llm = LocalLLM(args.model, think=think, num_ctx=args.num_ctx, num_predict=4096)

    if not llm.is_server_running():
        raise SystemExit("Ollama server is not running.")
    if not llm.is_model_available():
        raise SystemExit(f"Model not found. Run: ollama pull {args.model}")

    prompt = build_prompt(rec)
    print(f"Question {args.index}: {rec['financebench_id']} ({rec['company']})")
    print(rec["question"][:300], "\n")

    out = llm.generate(prompt, system=SYSTEM_PROMPT)

    print("=" * 70)
    print("MODEL RESPONSE")
    print("=" * 70)
    print(out["response"])

    print("\n" + "=" * 70)
    print("PARSED vs EXPECTED")
    print("=" * 70)
    parsed, err = parse_response(out["response"])
    if parsed is None:
        print("PARSE FAILED:", err)
    else:
        print("Model final answer :", parsed["final_answer"])
        print("Model operands     :", parsed.get("operands"))
    print("Expected answer    :", rec["expected_value"], f"({rec['expected_unit']})")
    print("Expected formula   :", rec["expected_formula"])
    print("Expected operands  :", rec["expected_operands"])

    print("\n" + "=" * 70)
    print("RUN INFO")
    print("=" * 70)
    print(f"prompt tokens: {out['prompt_tokens']} (context window {args.num_ctx})")
    print(f"output tokens: {out['completion_tokens']}")
    print(f"time: {out['total_duration_s']:.1f}s | truncated: {out['truncated']}")
    if out["prompt_tokens"] and out["prompt_tokens"] >= args.num_ctx - 100:
        print("WARNING: prompt may have been cut off. Raise --num_ctx.")


if __name__ == "__main__":
    main()