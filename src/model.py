"""
src/model.py

Common interface for local open-weight LLMs served by Ollama.
Every model (Qwen3, Llama, Gemma, ...) is used through the same LocalLLM
class, so the benchmark only changes the model name.
"""

import re
import time

import requests

THINK_PATTERN = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL)


class LocalLLM:
    def __init__(
        self,
        model_name,
        host="http://localhost:11434",
        temperature=0.0,
        seed=42,
        num_ctx=8192, 
        num_predict=2048,
        think=None,
        timeout=600,
        max_retries=2,
    ):
        self.model_name = model_name
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.think = think
        self.timeout = timeout
        self.max_retries = max_retries

    # ------------------------------------------------------------------ #
    # Server helpers
    # ------------------------------------------------------------------ #
    def is_server_running(self):
        try:
            return requests.get(self.host, timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def is_model_available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=10)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
            return self.model_name in names or f"{self.model_name}:latest" in names
        except requests.RequestException:
            return False

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def generate(self, prompt, system=None):
        """
        Send one prompt to the model.

        Returns a dict:
            model, response (final answer only), thinking (reasoning, if any),
            raw_response, prompt_tokens, completion_tokens, total_duration_s
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }

        if self.think is not None:
            payload["think"] = self.think

        data = self._post_with_retries(payload)

        message = data.get("message", {})
        raw = message.get("content", "") or ""
        thinking = message.get("thinking", "") or ""

        match = THINK_PATTERN.search(raw)
        if match:
            thinking = thinking or match.group(1).strip()
            raw_clean = THINK_PATTERN.sub("", raw).strip()
        else:
            raw_clean = raw.strip()

        return {
            "model": self.model_name,
            "response": raw_clean,
            "thinking": thinking,
            "raw_response": raw,
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
            "total_duration_s": data.get("total_duration", 0) / 1e9,
            "truncated": data.get("done_reason") == "length",
        }

    def _post_with_retries(self, payload):
        url = f"{self.host}/api/chat"
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(url, json=payload, timeout=self.timeout)
                if r.status_code == 404:
                    raise RuntimeError(
                        f"Model '{self.model_name}' not found. "
                        f"Run: ollama pull {self.model_name}"
                    )
                r.raise_for_status()
                return r.json()
            except RuntimeError:
                raise
            except requests.RequestException as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(2 * (attempt + 1))
        raise ConnectionError(
            f"Could not get a response from Ollama at {self.host}: {last_error}"
        )


if __name__ == "__main__":
    llm = LocalLLM("qwen3:4b")
    print("Server running:", llm.is_server_running())
    print("Model available:", llm.is_model_available())
    out = llm.generate(
        "Calculate the percentage growth from 100 to 125. "
        "Show the formula and final answer."
    )
    print(out["response"])
    print(f"\n{out['completion_tokens']} tokens in {out['total_duration_s']:.1f}s "
          f"(truncated={out['truncated']})")