from src.evaluate import answer_correct, eval_formula, in_context, context_numbers, to_millions


def rec(value, decimals=2):
    return {"expected_value": value, "rounding_decimals": decimals}


def test_answer_rounding():
    assert answer_correct(24.2579, rec(24.26)) == (True, True)
    assert answer_correct(1.91, rec(1.9, 1)) == (True, True)
    assert answer_correct(0.6284, rec(0.66)) == (False, False)


def test_answer_scale_mixup():
    strict, any_scale = answer_correct(0.308, rec(30.8, 1))
    assert not strict and any_scale


def test_eval_formula_numbers():
    assert abs(eval_formula("6489 / ((282 + 253) / 2)", []) - 24.2579) < 1e-3
    assert eval_formula("Growth = (125 - 100) / 100 * 100 = 25%", []) == 25.0
    assert eval_formula("(1,577 - 1,373) / 1,373", []) is not None


def test_eval_formula_names():
    ops = [{"metric": "Revenue", "value": 100.0}, {"metric": "Cost", "value": 60.0}]
    assert eval_formula("(Revenue - Cost) / Revenue", ops) == 0.4


def test_eval_formula_rejects_code():
    assert eval_formula("__import__('os').system('ls')", []) is None
    assert eval_formula("Net Revenues / (Average PP&E)", []) is None


def test_grounding_helpers():
    nums = context_numbers("Total net revenues $ 6,489 and PP&E 282")
    assert in_context(6489, nums)
    assert in_context(6.489, nums)        # billions vs millions
    assert not in_context(7000, nums)
    assert to_millions(629551, "USD thousands") == 629.551


def test_any_scale_after_rounding():
    # -1.53% as a ratio is -0.0153, which rounds to the expected -0.02
    strict, any_scale = answer_correct(-1.53, rec(-0.02))
    assert not strict and any_scale


def test_arith_consistent_rounded_answer():
    from src.evaluate import arith_consistent
    assert arith_consistent(0.1839, 0.2, 1)        # answer rounded to 1 decimal
    assert arith_consistent(0.0543, 5.43, 2)       # ratio vs percent
    assert not arith_consistent(0.1839, 0.4, 1)


def test_operand_sign_ignored(tmp_path):
    import json
    from src.evaluate import score_file
    ref = {"financebench_id": "x", "company": "C", "evaluation_type": "calculation",
           "expected_value": 9068, "rounding_decimals": 0, "context": "11512 2763 (5207)",
           "expected_operands": [{"value": 11512, "unit": "USD millions"},
                                 {"value": 2763, "unit": "USD millions"},
                                 {"value": -5207, "unit": "USD millions"}]}
    row = {"financebench_id": "x", "parsed": {"final_answer": 9068, "calculation": "11512 + 2763 - 5207",
           "operands": [{"metric": "a", "value": 11512, "unit": "USD millions"},
                        {"metric": "b", "value": 2763, "unit": "USD millions"},
                        {"metric": "c", "value": 5207, "unit": "USD millions"}]}}
    p = tmp_path / "run.jsonl"
    p.write_text(json.dumps(row) + "\n")
    (r,) = score_file(p, {"x": ref})
    assert r["n_matched_operands"] == 3 and r["arith_consistent"]


def test_any_scale_does_not_forgive_thousands():
    # 12.645 vs 12,645 is not a percent/decimal slip; it must not get credit
    assert answer_correct(12.645, rec(12645, 0)) == (False, False)
    assert answer_correct(12645000, rec(12645, 0)) == (False, False)
