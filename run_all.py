"""
run_all.py

Run every benchmark question through one model and save one JSON line per
question. An interrupted run resumes where it stopped.

Usage (from project root):
    python run_all.py --api --model gpt-oss-120b-thinking-high --workers 4
    python run_all.py --api --model GLM-5.3-thinking-high --limit 3
    python run_all.py --model qwen3:4b --think off          # local Ollama
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.model import LocalLLM
from src.prompts import SYSTEM_PROMPT, build_prompt, parse_response

DATA_PATH = "data/processed/annotated_benchmark_completed.jsonl"
RESULTS_DIR = "results"


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done_ids(path):
    """IDs already saved without an error. Rows with an error are retried."""
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if not row.get("error"):
                        done.add(row["financebench_id"])
    return done


def drop_error_rows(path):
    """Remove failed rows so their retry does not leave duplicates."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    keep = [r for r in rows if not r.get("error")]
    if len(keep) != len(rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")


def run_one(llm, rec, base_row):
    row = dict(base_row, financebench_id=rec["financebench_id"],
               company=rec["company"])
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
    except Exception as e:  # keep going; the failure is recorded and retried next run
        row.update({"response": None, "parsed": None, "error": str(e)})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--api", action="store_true",
                    help="Use the VT ARC hosted API instead of local Ollama")
    ap.add_argument("--think", choices=["on", "off", "default"], default="off",
                    help="Local Qwen3 only")
    ap.add_argument("--num_ctx", type=int, default=16384)
    ap.add_argument("--num_predict", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1,
                    help="Questions sent at once (API only, max 8)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.api:
        from src.api_model import APILLM
        llm = APILLM(args.model)
        tag = "arc"
        settings = {"temperature": llm.temperature, "seed": llm.seed,
                    "max_tokens": llm.max_tokens}
        workers = max(1, min(args.workers, 8))
    else:
        is_qwen3 = "qwen3" in args.model
        think = ({"on": True, "off": False, "default": None}[args.think]
                 if is_qwen3 else None)
        tag = {True: "think-on", False: "think-off", None: "default"}[think]
        num_predict = args.num_predict or (8192 if think else 4096)
        llm = LocalLLM(args.model, think=think, num_ctx=args.num_ctx,
                       num_predict=num_predict)
        settings = {"temperature": llm.temperature, "seed": llm.seed,
                    "num_ctx": args.num_ctx, "num_predict": num_predict}
        workers = 1  # a laptop CPU gains nothing from parallel requests

    if not llm.is_server_running():
        raise SystemExit("Model server is not reachable.")
    if not llm.is_model_available():
        raise SystemExit(f"Model not available: {args.model}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe_name = args.model.replace(":", "-").replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"{safe_name}_{tag}.jsonl")

    records = load_records(DATA_PATH)
    if args.limit:
        records = records[:args.limit]
    drop_error_rows(out_path)
    done = load_done_ids(out_path)
    todo = [r for r in records if r["financebench_id"] not in done]
    print(f"Model: {args.model} ({tag}) | total {len(records)} | "
          f"already done {len(done)} | to run {len(todo)} | workers {workers}")
    print(f"Saving to: {out_path}\n")

    base_row = {"model": args.model, "think_mode": tag, "settings": settings,
                "run_date": time.strftime("%Y-%m-%d")}
    lock = threading.Lock()
    start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, llm, rec, base_row) for rec in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            fid = row["financebench_id"]
            if row.get("error"):
                status = f"ERROR {row['error'][:120]}"
            elif row["parsed"] is None:
                status = "parse-fail"
            else:
                status = f"answer={row['parsed']['final_answer']}"
            flags = " TRUNCATED" if row.get("truncated") else ""
            secs = row.get("duration_s") or 0
            print(f"[{i}/{len(todo)}] {fid} {row['company']}: {status} "
                  f"({secs:.0f}s){flags}", flush=True)

    print(f"\nFinished in {(time.time() - start) / 60:.1f} min. Results: {out_path}")


if __name__ == "__main__":
    main()
