"""
FunctionGemma wrapper for classification tasks.
Uses the model's function-calling format: we define a "classify" function and parse the output.
Requires: pip install transformers torch accelerate
Env: HUGGINGFACE_HUB_TOKEN or HF_TOKEN for model access
"""
from __future__ import annotations

import os
import re
from typing import Any


def _get_hf_token() -> str | None:
    """Get Hugging Face token from env (required for gated models like FunctionGemma)."""
    return os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or None

# Schema for classification — model outputs call:classify{category:<escape>X<escape>}
CLASSIFY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "classify",
        "description": "Classify the scenario into the correct category. Return the exact category label from the options provided.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "The exact category label from the options (e.g. billing_issue, urgent, phishing)",
                },
            },
            "required": ["category"],
        },
    },
}


def _parse_function_call(raw: str) -> str:
    """
    Parse FunctionGemma output: call:classify{category:<escape>value<escape>}
    Also handles plain text responses as fallback.
    """
    raw = raw.strip()
    # Try to extract from function call format
    match = re.search(r"call:classify\s*\{\s*category\s*:\s*<escape>\s*([^<]+)\s*<escape>", raw, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Alternative: category:"value" or category:value
    match = re.search(r"category\s*:\s*[\"']?([\w_]+)[\"']?", raw, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Fallback: return first line or full text (answer matcher will try to match)
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if lines:
        # Strip common prefixes
        first = lines[0]
        for prefix in ("The answer is", "Category:", "Answer:", "classification:"):
            if first.lower().startswith(prefix.lower()):
                first = first[len(prefix) :].strip().strip(".,\"'")
                break
        return first
    return raw


class FunctionGemmaChatWrapper:
    """
    Wraps FunctionGemma as a LangChain-compatible chat model.
    Has .invoke(messages) and returns an object with .content.
    """

    def __init__(self, model_id: str = "google/functiongemma-270m-it", device_map: str = "auto", max_new_tokens: int = 64):
        self.model_id = model_id
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoProcessor

        token = _get_hf_token()
        if not token:
            raise ValueError(
                "FunctionGemma requires HUGGINGFACE_HUB_TOKEN or HF_TOKEN in .env. "
                "Also accept the Gemma license at https://huggingface.co/google/functiongemma-270m-it"
            )
        self._processor = AutoProcessor.from_pretrained(self.model_id, token=token)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map=self.device_map,
            token=token,
        )
        self._model.eval()

    def invoke(self, messages: list) -> Any:
        """LangChain-style invoke. messages are SystemMessage, HumanMessage, etc."""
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

        # FunctionGemma needs developer + user; combine system prompt with user question
        full_user = f"{sys_content}\n\n{user_content}" if sys_content else user_content
        msg_list = [
            {"role": "developer", "content": "You are a model that can do function calling with the following functions."},
            {"role": "user", "content": full_user},
        ]

        inputs = self._processor.apply_chat_template(
            msg_list,
            tools=[CLASSIFY_SCHEMA],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                pad_token_id=self._processor.eos_token_id,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        generated = out[0][input_len:]
        raw = self._processor.decode(generated, skip_special_tokens=True)
        extracted = _parse_function_call(raw)

        class _Response:
            def __init__(self, c):
                self.content = c

        return _Response(extracted)
