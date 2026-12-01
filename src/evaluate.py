"""
src/evaluate.py

Score every results/*.jsonl file against the reference annotations.
Writes results/scores.csv (one row per question per run) and
results/summary.csv (one row per run).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prompts import to_float  # noqa: E402

REF_PATH = ROOT / "data/processed/annotated_benchmark_completed.jsonl"
RESULTS_DIR = ROOT / "results"
SCALE = {"thousand": 1e-3, "million": 1.0, "billion": 1e3}  # to USD millions
SAFE = re.compile(r"^[\d\s.+\-*/()eE]+$")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_millions(value, unit):
    u = (unit or "").lower()
    for word, factor in SCALE.items():
        if word in u:
            return value * factor
    return value


def close(a, b, rel=0.005):
    if a is None or b is None:
        return False
    return abs(a - b) <= max(rel * abs(b), 1e-9)


def answer_correct(pred, rec):
    """(strict, any_scale): strict = right as written; any_scale = right after
    fixing a percent/decimal or thousands/millions mix-up."""
    if pred is None:
        return False, False
    exp = rec["expected_value"]
    d = decimals(rec)
    strict = matches(pred, exp, d)
    any_scale = strict or any(matches(pred * f, exp, d)
                              for f in (100, 0.01, 1000, 0.001))
    return strict, any_scale


def matches(a, b, d):
    """Equal after rounding to d decimals, or within 1%."""
    return round(a, d) == round(b, d) or close(a, b, rel=0.01)


def decimals(rec):
    d = rec.get("rounding_decimals")
    return 2 if d is None else int(d)


def arith_consistent(calc, pred, d):
    """The model's own calculation matches its final answer, allowing for
    a percent/ratio switch and for the answer being rounded to d decimals."""
    return any(matches(calc * f, pred, d) for f in (1, 100, 0.01))


def context_numbers(text):
    nums = set()
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            nums.add(float(tok.replace(",", "")))
        except ValueError:
            pass
    return nums


def in_context(value, nums):
    v = abs(value)
    return any(close(v * f, n) for f in (1, 1e3, 1e-3, 1e6, 1e-6) for n in nums)


def eval_formula(formula, operands):
    """Recompute the model's own formula with its own operand values.
    Returns None when the formula can't be turned into plain arithmetic."""
    if not formula:
        return None
    expr = str(formula)
    for o in sorted(operands, key=lambda o: -len(str(o.get("metric", "")))):
        name = str(o.get("metric", "")).strip()
        if name:
            expr = re.sub(re.escape(name), f"({o['value']})", expr, flags=re.I)
    expr = (expr.replace("×", "*").replace("÷", "/").replace("^", "**")
                .replace(",", "").replace("%", "").replace("$", ""))
    for part in expr.split("="):
        part = part.strip()
        if SAFE.match(part) and re.search(r"[+\-*/]", part[1:]):
            try:
                return float(eval(part, {"__builtins__": {}}, {}))
            except Exception:
                continue
    return None


def score_file(path, refs):
    rows = []
    for r in load_jsonl(path):
        rec = refs.get(r["financebench_id"])
        if rec is None or rec["evaluation_type"] == "qualitative":
            continue
        parsed = r.get("parsed") or {}
        ops = []
        for o in parsed.get("operands") or []:
            if isinstance(o, dict) and to_float(o.get("value")) is not None:
                ops.append({**o, "value": to_float(o.get("value"))})
        pred = parsed.get("final_answer")
        strict, any_scale = answer_correct(pred, rec)

        exp_ops = rec["expected_operands"]
        # abs(): the reference stores outflows (e.g. capex) as negatives,
        # models usually report them as positive amounts
        matched = sum(
            any(close(abs(to_millions(o["value"], o.get("unit"))),
                      abs(to_millions(e["value"], e.get("unit")))) for o in ops)
            for e in exp_ops)
        nums = context_numbers(rec["context"])
        hallucinated = sum(not in_context(o["value"], nums) for o in ops)

        calc = eval_formula(parsed.get("calculation"), ops)
        if calc is None:
            calc = eval_formula(parsed.get("formula"), ops)
        consistent = None
        if calc is not None and pred is not None:
            consistent = arith_consistent(calc, pred, decimals(rec))

        rows.append({
            "run": path.stem,
            "financebench_id": r["financebench_id"],
            "company": rec["company"],
            "evaluation_type": rec["evaluation_type"],
            "parsed_ok": bool(parsed),
            "truncated": bool(r.get("truncated")),
            "pred": pred,
            "expected": rec["expected_value"],
            "answer_correct": strict,
            "answer_correct_any_scale": any_scale,
            "n_expected_operands": len(exp_ops),
            "n_matched_operands": matched,
            "all_operands_grounded": matched == len(exp_ops),
            "n_model_operands": len(ops),
            "n_hallucinated_operands": hallucinated,
            "arith_checkable": consistent is not None,
            "arith_consistent": consistent,
            "completion_tokens": r.get("completion_tokens"),
            "duration_s": r.get("duration_s"),
        })
    return rows


def summarize(df):
    g = df.groupby("run")
    out = pd.DataFrame({
        "questions": g.size(),
        "parse_rate": g["parsed_ok"].mean(),
        "answer_accuracy": g["answer_correct"].mean(),
        "answer_accuracy_any_scale": g["answer_correct_any_scale"].mean(),
        "operand_grounding": g["n_matched_operands"].sum() / g["n_expected_operands"].sum(),
        "hallucination_rate": g["n_hallucinated_operands"].sum() / g["n_model_operands"].sum(),
        "arith_checkable_rate": g["arith_checkable"].mean(),
        "arith_consistency": g.apply(
            lambda x: x.loc[x["arith_checkable"], "arith_consistent"].astype(float).mean(),
            include_groups=False),
        "right_answer_wrong_numbers": g.apply(
            lambda x: (x["answer_correct"] & ~x["all_operands_grounded"]).mean(),
            include_groups=False),
        "wrong_answer_right_numbers": g.apply(
            lambda x: (~x["answer_correct"] & x["all_operands_grounded"]).mean(),
            include_groups=False),
        "mean_completion_tokens": g["completion_tokens"].mean(),
        "mean_duration_s": g["duration_s"].mean(),
    })
    return out.round(3)


def main():
    refs = {r["financebench_id"]: r for r in load_jsonl(REF_PATH)}
    rows = []
    for path in sorted(RESULTS_DIR.glob("*.jsonl")):
        rows += score_file(path, refs)
    if not rows:
        raise SystemExit("No results files found in results/")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "scores.csv", index=False)
    summary = summarize(df)
    summary.to_csv(RESULTS_DIR / "summary.csv")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
