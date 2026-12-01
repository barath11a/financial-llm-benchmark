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
