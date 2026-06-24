# Enterprise AI Assistant (FastAPI + Groq)

A simple but production-minded enterprise assistant. It accepts a natural-language question, reasons with an LLM (via Groq), and performs **real business actions** through tool calling — creating tickets, fetching employee/customer records, and generating reports. Mock data backs the actions so the system is fully functional end-to-end with no external services beyond the LLM.

---

## 1. Architecture

client ──POST /ask──▶ FastAPI (validation + guardrails)
                        │
                        ▼
                  Agent (app/agent.py)
                        │
               Groq chat.completions + tools
            ┌───────────┼───────────┐
            ▼           ▼           ▼
      create_ticket  fetch_employee  generate_report
                                    (app/tools.py, mock data)

                  ▼
Conversation memory (app/memory.py, bounded per session)

**Agentic loop:** the agent sends the question + bounded history to Groq with the tool schema. If the model requests one or more tools, the agent executes them locally, feeds the JSON results back, and loops (bounded by `MAX_TOOL_ROUNDS`) until the model returns a final natural-language answer.

| File | Responsibility |
|------|----------------|
| app/main.py | FastAPI app, routes (`/ask`, `/reset`, `/health`), error handling |
| app/schemas.py | Pydantic request/response models + input guardrails |
| app/agent.py | Groq orchestration, tool-calling loop, fallback logic |
| app/tools.py | Mock business actions + JSON schema advertised to the LLM |
| app/memory.py | Thread-safe, bounded per-session conversation memory |
| app/config.py | Env-based configuration |

---

## 2. Setup & Run

```powershell
# from .\Agentic_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# configure your Groq key
copy .env.example .env
# then edit .env and set GROQ_API_KEY="..."

# run the API
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive Swagger UI.

### Example request

```powershell
curl -X POST http://127.0.0.1:8000/ask `
-H "Content-Type: application/json" `
-d '{"question":"Look up employee E1001 and open a high priority ticket; her laptop won''t boot.",
"session_id":"u1"}'
```

### Example response (shape)

```json
{
  "answer": "I found Asha Verma (Senior Backend Engineer) and opened ticket TKT-481923 (high).",
  "session_id": "u1",
  "actions": [
    {
      "name": "fetch_employee",
      "arguments": {"employee_id": "E1001"},
      "result": {"name": "Asha Verma", "...": "..."}
    },
    {
      "name": "create_ticket",
      "arguments": {"title": "Laptop won't boot", "priority": "high"},
      "result": {"ticket_id": "TKT-481923", "status": "open"}
    }
  ],
  "fallback": false,
  "error": null
}
```

---

## 3. The Engineering Improvement

The task asks for **one** real improvement; this solution implements several, with **API/tool calling** and **conversation memory** as the headline upgrades.

### What changed vs. a basic implementation

A "basic" version would be a single prompt → single completion → return text. This version adds:

1. **API / tool calling (primary).** Business actions are exposed to the LLM as typed functions. The model decides *which* action to run and *with what arguments*; the agent executes it and returns the real data to ground its answer. This is the difference between an assistant that *talks about* opening a ticket and one that *actually opens* it. See `TOOLS_SCHEMA` and the loop in `app/agent.py`.

2. **Conversation memory (bounded).** Per-`session_id` sliding window (`app/memory.py`) lets follow-ups work ("and what's her email?"). The window is capped (`MAX_HISTORY_TURNS`) to control token cost, and trimming never strips a `tool` message from its parent `assistant` tool-call (which would be an invalid message sequence).

3. **Request validation & guardrails.** `AskRequest` rejects empty/oversized input and basic prompt-injection patterns, returning a clean `422` rather than wasting an LLM call.

4. **Error handling & fallback.** Missing API key, tool exceptions, malformed tool arguments, and LLM/network failures all degrade gracefully into a `fallback` response with an `error` field — never an unhandled `500`.

5. **Observability.** Every response includes an `actions` trace of which tools ran, their arguments, and their results — useful for debugging and auditing.

---

## 4. Two Test Inputs

Run the live demo (needs a real key):

```powershell
python demo.py
```

| # | Type | Question | Expected behaviour |
|---|------|----------|--------------------|
| 1 | Normal business query | "Look up employee E1001 and open a high priority ticket because her laptop won't boot." | Agent calls `fetch_employee` then `create_ticket`, returns a summary with a real ticket id. |
| 2 | Challenging / ambiguous | "Can you get me the report?" | Required `report_type` is missing → agent asks a clarifying question instead of guessing. |

Automated tests (no network — scripted fake Groq client) cover both, plus guardrails:

```powershell
pytest -q
```

- `tests/test_api.py` exercises: (1) a normal query that triggers a tool call, (2) an ambiguous query that produces a clarification, (3) empty input rejected by validation, (4) a prompt-injection attempt rejected by guardrails.
- `tests/test_tools.py` covers the mock business actions directly.

---

## 5. Key Engineering Decisions

- **Groq function-calling over hand-rolled parsing.** Lets the model pick tools and arguments natively; far more robust than regex/intent classification.
- **Tools as plain Python functions + a registry.** Adding a new business action is ~10 lines (function + schema entry); no framework lock-in.
- **Bounded everything.** History window and tool-round count are capped to keep latency, cost, and failure modes predictable.
- **Stateless-friendly memory abstraction.** In-memory now; the `ConversationMemory` interface can be swapped for Redis/DB without touching the agent.
- **Fail safe, not loud.** External failures become structured fallback responses so the API contract stays stable for callers.

<!-- uvicorn app.main:app --reload --port 8080 -->