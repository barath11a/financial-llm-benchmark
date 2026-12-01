"""
src/api_model.py

Client for the VT ARC hosted LLM API (OpenAI-compatible).
Returns the same dict as LocalLLM.generate so run_all.py works unchanged.
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ARC_BASE_URL = "https://llm-api.arc.vt.edu/api/v1"


class APILLM:
    def __init__(self, model_name, temperature=0.0, seed=42,
                 max_tokens=6000, timeout=1800):
        key = os.getenv("ARC_API_KEY")
        if not key:
            raise SystemExit("ARC_API_KEY is missing from .env. "
                             "Create a key at llm.arc.vt.edu and add it.")
        self.model_name = model_name
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens  # ARC rejects > 8000 without streaming
        # max_retries makes the client wait and retry on HTTP 429 / 503
        self.client = OpenAI(api_key=key, base_url=ARC_BASE_URL,
                             timeout=timeout, max_retries=5)

    def is_server_running(self):
        return True

    def is_model_available(self):
        return True

    def generate(self, prompt, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        start = time.time()
        r = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            seed=self.seed,
            max_tokens=self.max_tokens,
        )
        choice = r.choices[0]
        text = choice.message.content or ""
        # ARC returns reasoning as `reasoning`; other servers use `reasoning_content`
        thinking = (getattr(choice.message, "reasoning", None)
                    or getattr(choice.message, "reasoning_content", None) or "")
        return {
            "model": self.model_name,
            "response": text.strip(),
            "thinking": thinking,
            "raw_response": text,
            "prompt_tokens": r.usage.prompt_tokens if r.usage else None,
            "completion_tokens": r.usage.completion_tokens if r.usage else None,
            "total_duration_s": time.time() - start,
            "truncated": choice.finish_reason == "length",
        }
