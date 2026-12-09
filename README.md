# financial-llm-benchmark

## What this is

This project tests whether LLMs that answer financial questions correctly also use the right numbers to get there. Most benchmarks only check the final answer. On FinanceBench questions, we also check every intermediate number (operand) the model uses: whether it matches the reference operands, whether it appears in the source filing at all, and whether the model's own arithmetic actually produces its final answer. A model can get the right answer from the wrong numbers, or apply the right formula to numbers it invented. This benchmark measures both.

## Setup

You need Python 3.10+ and a VT account.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then create an API key at [llm.arc.vt.edu](https://llm.arc.vt.edu): your profile → Settings → Account → API keys. Put it in `.env` as `ARC_API_KEY=sk-...`.

- **Keys are personal.** Do not share your key, paste it in chat, or commit it. `.env` is git-ignored; keep it that way.
- **You must be on the VT Campus VPN.** Off the VPN, the ARC API returns `403` to every request, even with a valid key.

## Run

Each command runs all 50 questions through one model and writes `results/<model>_arc.jsonl`. If a run is interrupted, rerun the same command: it resumes where it stopped and retries any rows that failed with an error.

```bash
python run_all.py --api --model gpt-oss-120b-thinking-high --workers 4
python run_all.py --api --model GLM-5.3-thinking-high --workers 4
python run_all.py --api --model DeepSeek-V4.1-Flash --workers 4
python run_all.py --api --model gpt-oss-120b-thinking-low --workers 4
python run_all.py --api --model DeepSeek-V4.1-Flash-thinking-low --workers 4
```

Every run uses the same prompt, temperature 0, seed 42, and `max_tokens` 6,000 (ARC rejects non-streaming requests above 8,000). Add `--limit 3` for a quick test. Local Ollama models still work without `--api`, for example `python run_all.py --model qwen3:4b --think off`.

## Evaluate and plot

```bash
python src/evaluate.py            # writes results/scores.csv and results/summary.csv
python src/visualize.py           # writes the PNGs in figures/
python src/perturbation_check.py  # checks the grounding test actually fires
python -m pytest -q tests         # tests for the scoring functions
```

- `results/scores.csv`: one row per question per run, with every label below.
- `results/summary.csv`: one row per run, with the metrics below.
- `figures/`: `main_comparison.png`, `accuracy_vs_grounding.png`, `reasoning_ablation.png`, `cost.png`, `per_question_heatmap.png`.

Of the 50 questions, 39 are scored (`calculation` or `extraction`). The 11 qualitative questions are run but not scored.

## Metrics

| Metric | How it is computed |
| --- | --- |
| `answer_accuracy` | The final answer equals the reference after rounding to the question's `rounding_decimals`, or is within 1% |
| `answer_accuracy_any_scale` | Also counts answers that are off only by ×100 or ×1000, such as 0.308 for 30.8% |
| `operand_grounding` | Share of reference operands the model used, after converting thousands/millions/billions and ignoring sign |
| `hallucination_rate` | Share of the model's operands that appear nowhere in the evidence text, at any scale |
| `arith_consistency` | The model's `calculation` (or `formula`), recomputed in Python, matches its own final answer within 1% or after rounding; only over rows where it can be recomputed |
| `right_answer_wrong_numbers` | Correct final answer, but at least one reference operand missing |
| `wrong_answer_right_numbers` | All reference operands found, but the final answer is wrong |

Operand matching ignores sign because the reference annotations store cash outflows (such as capital expenditures) as negative numbers, while models report them as positive amounts.

## Results

Runs from 2026-12-01 on VT ARC, 39 scored questions each.

| Run | Reasoning | Accuracy | Any-scale accuracy | Operand grounding | Hallucination | Arith. consistency | Right answer, wrong numbers | Wrong answer, right numbers | Mean tokens | Mean s/question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-120b-thinking-high | High | 79.5% | 87.2% | 83.7% | 0.0% | 100.0% | 0.0% | 7.7% | 2,584 | 25.9 |
| GLM-5.3-thinking-high | High | 94.9% | 97.4% | 99.2% | 0.0% | 100.0% | 0.0% | 2.6% | 505 | 12.0 |
| DeepSeek-V4.1-Flash | High | 92.3% | 97.4% | 98.4% | 0.0% | 100.0% | 0.0% | 2.6% | 940 | 6.9 |
| gpt-oss-120b-thinking-low | Low | 87.2% | 94.9% | 99.2% | 0.0% | 97.2% | 0.0% | 10.3% | 626 | 6.6 |
| DeepSeek-V4.1-Flash-thinking-low | Low | 94.9% | 97.4% | 98.4% | 0.0% | 100.0% | 0.0% | 0.0% | 734 | 4.8 |

What stands out:

- **No model hallucinated an operand, and no model got a right answer from wrong numbers.** With the evidence passage in the prompt, every model copied its numbers from it. A rate of 0.0% cannot by itself tell a strict test from a lenient one, so `src/perturbation_check.py` shifts all 629 reported operands by a random 2–5% and re-runs the same grounding test: it flags 82.6% of them on average over 20 seeds (range 80.1–86.5%), against 0.0% unperturbed. The ones it misses are shifted values that land within tolerance of another number in the same evidence passage, which bounds how sensitive this measure can be on short passages.
- **Most wrong answers are scale mix-ups, not wrong numbers.** The model gives a percent where the reference expects a ratio, or the reverse (for example 79.82 for 0.80). `answer_accuracy_any_scale` counts these as correct. The remaining misses come from choosing different line items (for example, gpt-oss added content amortization into Netflix's "D&A") or from running out of tokens.
- **gpt-oss-120b does worse at high reasoning effort than at low.** At high effort, 4 of its 39 scored answers used up the 6,000-token limit before writing the answer, and each of those counts as wrong.
- **GLM-5.3 and DeepSeek-V4.1-Flash are close.** They differ by one question, which is within noise at this sample size.
- **Two questions are missed by every run:** AES Corporation (10420) and Coca-Cola (03473). On AES, every model answered between −1.42% and −1.53% against a reference of −0.02. These two reference annotations should be checked first.

![Main comparison](figures/main_comparison.png)
![Accuracy vs. grounding](figures/accuracy_vs_grounding.png)
![Reasoning ablation](figures/reasoning_ablation.png)
![Cost](figures/cost.png)
![Per-question heatmap](figures/per_question_heatmap.png)

## Limitations

- **Models.** These are open-weight models hosted by VT ARC, not frontier models such as GPT-5, Claude or Gemini.
- **Retrieval is not tested.** FinanceBench supplies the evidence passage, so this tests reading and computing from given text, not finding the right page in a filing. That is likely one reason the hallucination rate is 0%.
- **Small sample.** With 39 scored questions, one question is about 2.6 percentage points. Differences of a question or two are not meaningful.
- **Reproducibility.** ARC may ignore the seed. In testing, GLM gave 24.25 on one call and 24.26 on another with identical settings. Results can also change if ARC updates a model behind the same name.
- **Run dates.** All runs are from 2026-12-01.
- **Token cap.** `max_tokens` is 6,000 because of ARC's 8,000-token limit for non-streaming requests. This penalizes models that reason at length (see gpt-oss-120b-thinking-high).
- **Reference annotations** (expected operands, formulas and rounding) were AI-assisted and still need a human check.
