"""
Quick test script to inspect Reka API response format.
Run: python test_reka.py
"""
import os
import json

from dotenv import load_dotenv
load_dotenv()

def test_reka_direct():
    """Test Reka API directly via their SDK."""
    try:
        from reka import Reka
        client = Reka(api_key=os.environ.get("REKA_API_KEY"))
        resp = client.chat.create(
            model="reka-flash-3",
            messages=[{"role": "user", "content": "What is 2 + 2? Answer with only the number."}],
        )
        print("=== Reka SDK raw response type ===")
        print(type(resp))
        print()
        print("=== Reka SDK raw response ===")
        print(resp)
        print()
        print("=== Reka SDK response dir() ===")
        print([x for x in dir(resp) if not x.startswith("_")])
        print()
        if hasattr(resp, "responses"):
            print("=== resp.responses ===")
            print(resp.responses)
            print("type:", type(resp.responses))
            if resp.responses:
                r0 = resp.responses[0]
                print("resp.responses[0] type:", type(r0))
                print("resp.responses[0]:", r0)
                print("resp.responses[0] dir:", [x for x in dir(r0) if not x.startswith("_")])
                if hasattr(r0, "message"):
                    print("r0.message:", r0.message)
                    print("r0.message type:", type(r0.message))
                    if hasattr(r0.message, "content"):
                        print("r0.message.content:", r0.message.content)
                        print("r0.message.content type:", type(r0.message.content))
        if hasattr(resp, "message"):
            print("=== resp.message ===")
            print(resp.message)
            print("resp.message.content:", getattr(resp.message, "content", "N/A"))
    except ImportError as e:
        print("reka not installed:", e)
    except Exception as e:
        print("Error:", type(e).__name__, str(e))
        import traceback
        traceback.print_exc()


def test_reka_langchain():
    """Test Reka via LangChain ChatReka (what evaluator uses)."""
    print("\n" + "=" * 50)
    print("=== LangChain ChatReka ===")
    try:
        from langchain_community.chat_models.reka import ChatReka
        from langchain_core.messages import HumanMessage

        llm = ChatReka(model="reka-flash-3", temperature=0)
        resp = llm.invoke([HumanMessage(content="What is 2 + 2? Answer with only the number.")])
        print("Response type:", type(resp))
        print("Response:", resp)
        print("resp.content type:", type(resp.content))
        print("resp.content:", repr(resp.content))
        if isinstance(resp.content, list):
            print("Content is list, len:", len(resp.content))
            for i, item in enumerate(resp.content):
                print(f"  [{i}]: type={type(item)}, value={repr(item)[:100]}")
    except Exception as e:
        print("Error:", type(e).__name__, str(e))
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("Testing Reka API output format...\n")
    test_reka_direct()
    test_reka_langchain()
