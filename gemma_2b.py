"""
Gemma 2 2B IT wrapper for classification.
Standard chat model — no function-calling format. Stronger than FunctionGemma 270M.
Requires: pip install transformers torch accelerate
Env: HUGGINGFACE_HUB_TOKEN or HF_TOKEN (Gemma is gated)
"""
from __future__ import annotations

import os
from typing import Any


def _get_hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or None


def _extract_answer(raw: str) -> str:
    """Extract the classification answer from model output (first line, strip prefixes)."""
    raw = raw.strip()
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if not lines:
        return raw
    first = lines[0]
    for prefix in ("The answer is", "Category:", "Answer:", "classification:", "The category is"):
        if first.lower().startswith(prefix.lower()):
            first = first[len(prefix) :].strip().strip(".,\"'")
            break
    return first


class Gemma2BChatWrapper:
    """
    Wraps Gemma 2 2B IT as a LangChain-compatible chat model.
    Has .invoke(messages) and returns an object with .content.
    """

    def __init__(
        self,
        model_id: str = "google/gemma-2-2b-it",
        device_map: str = "auto",
        max_new_tokens: int = 64,
    ):
        self.model_id = model_id
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = _get_hf_token()
        if not token:
            raise ValueError(
                "Gemma 2 2B requires HUGGINGFACE_HUB_TOKEN or HF_TOKEN in .env. "
                "Also accept the license at https://huggingface.co/google/gemma-2-2b-it"
            )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map=self.device_map,
            token=token,
        )
        self._model.eval()

    def invoke(self, messages: list) -> Any:
        """LangChain-style invoke."""
        self._ensure_loaded()
        import torch

        sys_content = ""
        user_content = ""
        for m in messages:
            content = getattr(m, "content", str(m))
            tname = type(m).__name__
            if "System" in tname or "system" in tname.lower():
                sys_content = content
            else:
                user_content = content

        full_user = f"{sys_content}\n\n{user_content}" if sys_content else user_content
        chat_messages = [{"role": "user", "content": full_user}]

        inputs = self._tokenizer.apply_chat_template(
            chat_messages,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        if not isinstance(inputs, dict):
            inputs = {"input_ids": inputs}
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                pad_token_id=self._tokenizer.eos_token_id,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1] if inputs["input_ids"].dim() > 1 else inputs["input_ids"].shape[0]
        generated = out[0][input_len:]
        raw = self._tokenizer.decode(generated, skip_special_tokens=True)
        extracted = _extract_answer(raw)

        class _Response:
            def __init__(self, c):
                self.content = c

        return _Response(extracted)
