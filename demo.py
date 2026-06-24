"""Manual end-to-end demo script (requires a real GROQ_API_KEY in .env).

Runs the two required test inputs against the live agent and prints results:
1. Normal business query (fetch employee + create a ticket).
2. Challenging query (ambiguous / incomplete).

Usage:
    python demo.py
"""
import json

from app.agent import agent


def show(title: str, question: str, session_id: str = "demo") -> None:
    print("=" * 70)
    print(f"{title}\nQ: {question}")
    print("=" * 70)
    resp = agent.ask(question=question, session_id=session_id)
    print("ANSWER:", resp.answer)
    if resp.actions:
        print("ACTIONS:")
        for a in resp.actions:
            print(f" - {a.name}({json.dumps(a.arguments)}) -> {json.dumps(a.result)}")
    if resp.fallback:
        print("FALLBACK:", resp.error)
    print()


if __name__ == "__main__":
    # 1) Normal business query that requires a real action.
    show(
        "TEST 1 - Normal business query",
        "Look up employee E1001 and open a high priority ticket because her laptop won't boot.",
    )

    # 2) Challenging / ambiguous query.
    show(
        "TEST 2 - Challenging / ambiguous query",
        "Can you get me the report?",
    )