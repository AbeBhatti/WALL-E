"""Quick test: verify Groq API key works with Llama 3.2 3B."""
import os
from pathlib import Path

Path(".env").exists() and __import__("dotenv").load_dotenv()

key = os.environ.get("GROQ_API_KEY", "")
model_choice = os.environ.get("EVAL_MODEL") or os.environ.get("Eval_Model", "")

print(f"GROQ_API_KEY: {'set (' + key[:8] + '...)' if key else 'MISSING'}")
print(f"EVAL_MODEL: {model_choice or '(not set)'}")
print()

if not key:
    print("ERROR: Add GROQ_API_KEY to .env (get free key at console.groq.com)")
    exit(1)

try:
    from langchain_groq import ChatGroq
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    r = llm.invoke([
        SystemMessage(content="Reply with only one word: hello"),
        HumanMessage(content="Say hello"),
    ])
    out = getattr(r, "content", str(r)).strip()
    print(f"Groq OK. Response: {out[:80]}")
except Exception as e:
    print(f"Groq ERROR: {e}")
    if "401" in str(e) or "invalid" in str(e).lower() or "authentication" in str(e).lower():
        print("  -> Likely bad/expired API key. Get a new one at console.groq.com")
