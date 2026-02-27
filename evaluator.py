"""
Evaluator for Automated Prompt Optimizer.
Runs a system prompt + scenario through Reka Flash (or GPT-4o-mini fallback),
parses the response, and returns pass/fail with error analysis.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from answer_matcher import _is_answer_match
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()


@dataclass
class EvalResult:
    passed: bool
    model_response: str
    error_analysis: str


def _extract_content(resp) -> str:
    """Extract string from model response. Reka returns content as list of {type, text} dicts."""
    content = getattr(resp, "content", str(resp))
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(parts).strip() if parts else ""
    return str(content).strip()


def _get_small_model():
    """
    Model being optimized (the one we improve prompts for).
    Set EVAL_MODEL: reka-flash-3 (default), gpt-5-mini, gpt-4o-mini, gpt-3.5-turbo, llama-3.2-3b, function-gemma, or gemma-2-2b.
    llama-3.2-3b uses Groq (free tier) — requires GROQ_API_KEY.
    function-gemma/gemma-2-2b require: pip install transformers torch accelerate, HUGGINGFACE_HUB_TOKEN
    """
    choice = (
        os.environ.get("EVAL_MODEL") or os.environ.get("Eval_Model") or "reka-flash-3"
    ).strip().lower()
    if choice == "gpt-3.5-turbo":
        return ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    if choice == "gpt-5-mini":
        return ChatOpenAI(model="gpt-5-mini", temperature=0)
    if choice == "gpt-4o-mini":
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    if choice in ("llama-3.2-3b", "llama-3.2", "llama-3.1-8b", "groq"):
        from langchain_groq import ChatGroq
        # llama-3.2-3b-preview deprecated 04/2025; use llama-3.1-8b-instant
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    if choice == "function-gemma":
        from function_gemma import FunctionGemmaChatWrapper
        return FunctionGemmaChatWrapper()
    if choice == "gemma-2-2b":
        from gemma_2b import Gemma2BChatWrapper
        return Gemma2BChatWrapper()
    try:
        from langchain_community.chat_models.reka import ChatReka
        return ChatReka(model="reka-flash-3", temperature=0)
    except Exception:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def _get_meta_llm():
    """GPT-4o-mini for error analysis and prompt rewriting."""
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def evaluate(system_prompt: str, scenario: dict, debug: bool = False) -> EvalResult:
    """
    Run system_prompt + scenario through the small model.
    Returns passed, model_response, error_analysis.
    If debug=True, prints domain, raw response, correct answer, PASS/FAIL for iteration 0.
    """
    question = scenario.get("question", "")
    correct_raw = scenario.get("correct_answer", "")
    domain = scenario.get("domain", "general")
    model = _get_small_model()
    try:
        msgs = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]
        resp = model.invoke(msgs)
        raw = _extract_content(resp)
    except Exception as e:
        raw = ""
        if debug:
            print(f"    [DEBUG] domain={domain} | raw=<model failed: {e}> | correct={correct_raw} | FAIL")
        return EvalResult(
            passed=False,
            model_response="",
            error_analysis=f"Model call failed: {e}",
        )
    passed = _is_answer_match(raw, correct_raw)
    error_analysis = ""
    if not passed:
        error_analysis = _analyze_error(question, correct_raw, raw, "")
    if debug:
        status = "PASS" if passed else "FAIL"
        print(f"    [DEBUG] domain={domain} | raw={raw[:120]}{'...' if len(raw)>120 else ''} | correct={correct_raw} | {status}")
    return EvalResult(passed=passed, model_response=raw if isinstance(raw, str) else str(raw), error_analysis=error_analysis)


def _analyze_error(question: str, correct: str, model_response: str, extracted: str = "") -> str:
    """Identify WHY the model failed."""
    meta = _get_meta_llm()
    prompt = f"""Briefly analyze why this model response is wrong (1-2 sentences).
Question: {question[:200]}
Correct answer: {correct}
Model response: {model_response[:300]}

Common causes: wrong category chosen, misread scenario, gave explanation instead of label.
Answer in one short line:"""
    try:
        r = meta.invoke(prompt)
        return getattr(r, "content", str(r)).strip()[:300]
    except Exception:
        return "Unknown error; answer mismatch."
