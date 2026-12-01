"""
src/prompts.py

One prompt template and one parser, used identically for every model so the
comparison is fair.
"""

import json
import re

SYSTEM_PROMPT = (
    "You are a careful financial analyst. Answer using ONLY the financial "
    "evidence provided. Do not use outside knowledge."
)

USER_TEMPLATE = """Evidence from the company's filing:
\"\"\"
{context}
\"\"\"

Question:
{question}

Instructions:
1. Identify every number from the evidence that you need, with its fiscal year.
2. Write the formula you will use, then compute the result.
3. Finish with a JSON object in a ```json code block, in exactly this format:

```json
{{
  "operands": [
    {{"metric": "<name>", "year": <fiscal year>, "value": <number>, "unit": "<e.g. USD millions>"}}
  ],
  "formula": "<formula using the operand names>",
  "calculation": "<the same formula with the numbers plugged in, using only numbers and + - * / ( )>",
  "final_answer": <number only, no units or symbols>,
  "answer_unit": "<e.g. USD millions, percent, ratio, days>"
}}
```
"""


def build_prompt(record):
    """Build the user prompt from one benchmark record."""
    return USER_TEMPLATE.format(
        context=str(record["context"]).strip(),
        question=str(record["question"]).strip(),
    )


def to_float(x):
    """Convert things like '$1,234', '(56)', '30.8%' to a float. None if impossible."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    negative = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[^\d.\-eE]", "", s)
    try:
        v = float(s)
    except ValueError:
        return None
    return -abs(v) if negative else v


def parse_response(text):
    """
    Pull the structured JSON out of a model response.
    Returns (parsed_dict_or_None, error_message_or_None).
    """
    if not text:
        return None, "empty response"

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = list(reversed(fenced))  # prefer the last block

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])

    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "final_answer" in obj:
            obj["final_answer"] = to_float(obj.get("final_answer"))
            return obj, None

    return None, "no valid JSON with final_answer found"