"""
run_all.py

Run every benchmark question through one local model.
Results are saved after each question, so an interrupted run resumes
where it stopped.

Usage (from project root):
    python run_all.py --model qwen3:4b --think off
    python run_all.py --model qwen3:4b --think on
    python run_all.py --model llama3.1:8b
    python run_all.py --model gemma3:4b
    python run_all.py --model gemma3:4b --limit 3     # quick test
"""

import argparse
import json
import os
import time

from src.model import LocalLLM
from src.prompts import SYSTEM_PROMPT, build_prompt, parse_response

DATA_PATH = "data/processed/annotated_benchmark_completed.jsonl"
RESULTS_DIR = "results"


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done_ids(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["financebench_id"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--think", choices=["on", "off", "default"], default="off",
                    help="Only affects Qwen3")
    ap.add_argument("--num_ctx", type=int, default=16384)
    ap.add_argument("--num_predict", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    is_qwen3 = "qwen3" in args.model
    think = {"on": True, "off": False, "default": None}[args.think] if is_qwen3 else None
    think_tag = {True: "think-on", False: "think-off", None: "default"}[think]
    num_predict = args.num_predict or (8192 if think else 4096)

    llm = LocalLLM(args.model, think=think, num_ctx=args.num_ctx,
                   num_predict=num_predict)
    if not llm.is_server_running():
        raise SystemExit("Ollama server is not running.")
    if not llm.is_model_available():
        raise SystemExit(f"Model not found. Run: ollama pull {args.model}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe_name = args.model.replace(":", "-").replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"{safe_name}_{think_tag}.jsonl")

    records = load_records(DATA_PATH)
    if args.limit:
        records = records[:args.limit]
    done = load_done_ids(out_path)
    todo = [r for r in records if r["financebench_id"] not in done]
    print(f"Model: {args.model} ({think_tag}) | total {len(records)} | "
          f"already done {len(done)} | to run {len(todo)}")
    print(f"Saving to: {out_path}\n")

    start = time.time()
    for i, rec in enumerate(todo, 1):
        fid = rec["financebench_id"]
        row = {
            "financebench_id": fid,
            "company": rec["company"],
            "model": args.model,
            "think_mode": think_tag,
            "settings": {"temperature": llm.temperature, "seed": llm.seed,
                         "num_ctx": args.num_ctx, "num_predict": num_predict},
        }
        try:
            out = llm.generate(build_prompt(rec), system=SYSTEM_PROMPT)
            parsed, err = parse_response(out["response"])
            row.update({
                "response": out["response"],
                "thinking": out["thinking"],
                "parsed": parsed,
                "parse_error": err,
                "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"],
                "duration_s": out["total_duration_s"],
                "truncated": out["truncated"],
                "error": None,
            })
            status = ("parse-fail" if parsed is None else
                      f"answer={parsed['final_answer']}")
            flags = " TRUNCATED" if out["truncated"] else ""
            print(f"[{i}/{len(todo)}] {fid} {rec['company']}: {status} "
                  f"({out['total_duration_s']:.0f}s){flags}")
        except Exception as e:  # keep going; the failure is recorded
            row.update({"response": None, "parsed": None, "error": str(e)})
            print(f"[{i}/{len(todo)}] {fid}: ERROR {e}")

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    print(f"\nFinished in {(time.time() - start) / 60:.1f} min. Results: {out_path}")


if __name__ == "__main__":
    main()