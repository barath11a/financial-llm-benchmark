"""
src/perturbation_check.py

Sanity check for the operand-grounding (hallucination) test.

The headline hallucination rate is 0.0% on every run, which on its own cannot
tell a strict test from a lenient one: a test that never fires looks identical
to a test that has nothing to fire at. This script shifts every operand the
models actually reported by a random 2-5% in either direction and re-runs the
same grounding test, so the rate at which it catches a number that is no longer
in the evidence becomes measurable.

Reuses the scoring code in src/evaluate.py unchanged, so the test being
measured here is the one that produced results/summary.csv.

Usage:
    python src/perturbation_check.py
"""
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import (REF_PATH, RESULTS_DIR, context_numbers,  # noqa: E402
                          in_context, load_jsonl)
from src.prompts import to_float  # noqa: E402

PERTURB_LOW, PERTURB_HIGH = 0.02, 0.05  # shift each operand by 2-5%
N_SEEDS = 20
BASE_SEED = 42


def collect_operands():
    """Every operand the models reported, paired with its question's evidence numbers.

    Mirrors the operand filter in evaluate.score_file: a dict whose value
    parses as a number, on a question that is actually scored.
    """
    refs = {r["financebench_id"]: r for r in load_jsonl(REF_PATH)}
    items = []
    for path in sorted(RESULTS_DIR.glob("*.jsonl")):
        for r in load_jsonl(path):
            rec = refs.get(r["financebench_id"])
            if rec is None or rec["evaluation_type"] == "qualitative":
                continue
            nums = context_numbers(rec["context"])
            for o in (r.get("parsed") or {}).get("operands") or []:
                if isinstance(o, dict):
                    value = to_float(o.get("value"))
                    if value is not None:
                        items.append((value, nums))
    return items


def flag_rate(items, rng=None):
    """Share of operands the grounding test does not find in the evidence.

    With rng=None the operands are left alone, which gives the false-positive
    rate. With an rng each operand is first shifted by 2-5% in a random
    direction, which gives the detection rate.
    """
    if not items:
        raise SystemExit("No operands found - run src/evaluate.py first.")
    flagged = 0
    for value, nums in items:
        if rng is not None:
            shift = rng.uniform(PERTURB_LOW, PERTURB_HIGH) * rng.choice((-1, 1))
            value = value * (1 + shift)
        flagged += not in_context(value, nums)
    return flagged / len(items)


def main():
    items = collect_operands()
    zeros = sum(1 for value, _ in items if value == 0)
    baseline = flag_rate(items)
    rates = [flag_rate(items, random.Random(BASE_SEED + i)) for i in range(N_SEEDS)]

    print(f"operands reported across all runs : {len(items)}")
    print(f"unperturbed, flagged              : {100 * baseline:.1f}%  (false positives)")
    print(f"perturbed 2-5%, seed {BASE_SEED}          : {100 * rates[0]:.1f}%")
    print(f"perturbed 2-5%, mean of {N_SEEDS} seeds   : {100 * statistics.mean(rates):.1f}%"
          f"  (range {100 * min(rates):.1f}-{100 * max(rates):.1f}%)")
    if zeros:
        print(f"note: {zeros} operand(s) equal 0, which a relative shift cannot move")
    print()
    print("The share it misses are shifted values that land within the 0.5%")
    print("tolerance of some other number in the same evidence passage, which")
    print("bounds how sensitive the grounding test can be on short passages.")


if __name__ == "__main__":
    main()
