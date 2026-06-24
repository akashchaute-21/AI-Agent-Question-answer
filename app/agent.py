"""Core agent: orchestrates Groq LLM calls with tool (business-action) calling.

Flow:
    1. Build messages=system prompt + bounded conversation history + new question
    2. Ask LLM, advertising the available business tools.
    3. If the LLM requestes tool calls, execute them locally and feed results back.
    4. Loop until the LLM returns a final answer.
    5. Persist the turn to memory and return the answer plus an action trace.

Robustness: Every LLM call is wrapped so a failure degrades into a 
fallback response instead of 500.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from groq import Groq

from .config import settings
from .memory import memory
from .schemas import AskResponse, ToolCallTrace
from .tools import TOOL_REGISTRY, TOOLS_SCHEMA

logger = logging.getLogger("assistant.agent")

MAX_TOOL_ROUNDS = 4

SYSTEM_PROMPT = (
    "You are an enterprise assistant for an internal company portal. "
    "You help employees answer questions and perform business actions. "
    "via the provided tools: creating tickets, fetching employee data, and "
    "generating reports.\n"
    "Guidelines:\n"
    "- Use a tool whenever the user asks for an action or data it can provide.\n"
    "- If a request is ambiguous or missing required details, ask a brief "
    "clarifying question instead of guessing.\n"
    "- After a tool returns, summarize the result clearly for a business user.\n"
    "- Never invent employee data, ticket ids, or metrics; rely on tool output.\n"
    "- Keep answers concise and professional."
)


class Agent:
    def __init__(self) -> None:
        self._client : Groq | None = None

    @property
    # Lazily construct so the app can import or start even without key set.
    def client(self) -> Groq:
        if self._client is None:
            if not settings.groq_api_key:
                raise RuntimeError("Groq API key is not set in environment variables.")
            self._client = Groq(api_key=settings.groq_api_key)
        return self._client

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        func = TOOL_REGISTRY.get(name)
        if func is None:
            return {"error": f"Unknown tool: '{name}'."}
        try:
            return func(**arguments)
        except TypeError as exc:
            return {"error": f"Invalid arguments for tool '{name}': {exc}"}
        except Exception as exc:
            logger.exception("Tool execution failed")
            return {"error": f"Tool '{name}' execution failed: {exc}"}

    def ask(self, question: str, session_id: str) -> AskResponse:
        history = memory.get(session_id)
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": question})

        actions: list[ToolCallTrace] = []
        new_messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

        try:
            for _ in range(MAX_TOOL_ROUNDS):
                completion = self.client.chat.completions.create(
                    model=settings.groq_model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=0.2,
                )
                choice = completion.choices[0].message
                tool_calls = choice.tool_calls or []

                #Record the assistant turn (with any tool calls) for the loop.
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": choice.content or "",
                }
                if tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type":"function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ]
                messages.append(assistant_msg)
                new_messages.append(assistant_msg)

                if not tool_calls:
                    answer = choice.content or "I'm not sure how to help with that."
                    self._persist(session_id, new_messages)
                    return AskResponse(
                        answer=answer, session_id=session_id, actions=actions
                    )

                # Execute each requested tool and feed results back.
                for tc in tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = self.execute_tool(tc.function.name, args)
                    actions.append(
                        ToolCallTrace(
                            name=tc.function.name, arguments=args, result=result,
                        )
                    )
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": json.dumps(result),
                    }
                    messages.append(tool_msg)
                    new_messages.append(tool_msg)

            #Tool-round budget exhausted: summarize what we have.
            self._persist(session_id, new_messages)
            return AskResponse(
                answer=(
                    "I completed the requested actions but reached the reasoning "
                    "limit before composing a full summary. See the actions field "
                    "for results"
                ),
                session_id=session_id,
                actions=actions,
                fallback=True,
            )

        except RuntimeError as exc:
            #Configuration error(e.g. missing API KEY).
            return AskResponse(
                answer=(
                    "The assistant is not fully configured. Please set GROQ_API_KEY."
                ),
                session_id=session_id,
                actions=actions,
                fallback=True,
                error=str(exc),
            )
        except Exception as exc:
            logger.exception("Agent failure")
            return AskResponse(
                answer=(
                    "The assistant encountered an error while processing your request. "
                    "Please try again later."
                ),
                session_id=session_id,
                actions=actions,
                fallback=True,
                error=str(exc),
            )

    def _persist(self, session_id: str, new_messages: list[dict[str, Any]]) -> None:
        for msg in new_messages:
            memory.append(session_id, msg)


agent = Agent()