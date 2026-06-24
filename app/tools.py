"""Mock business actions exposed to the LLM as callable tools.

Each tool is a plain Python function returning JSON-serialisable data.
The TOOLS_SCHEMA describes them in the OpenAI/Groq function-calling format,
and TOOL_REGISTRY maps tool names to their implementations.

In a real system these functions would call ticketing systems, HR databases,
reporting services, etc. Here they use deterministic mock data so the demo is
fully functional end-to-end without external dependencies.
"""
from __future__ import annotations

import random
import string
from datetime import date, datetime
from typing import Any

# Mock data stores

_EMPLOYEES: dict[str, dict[str, Any]] = {
    "E1001": {
        "id": "E1001",
        "name": "Asha Verma",
        "department": "Engineering",
        "role": "Senior Backend Engineer",
        "email": "asha.verma@example.com",
        "location": "Bengaluru",
        "manager": "R. Iyer",
    },
    "E1002": {
        "id": "E1002",
        "name": "Daniel Cooper",
        "department": "Sales",
        "role": "Account Executive",
        "email": "daniel.cooper@example.com",
        "location": "London",
        "manager": "S. Mehta",
    },
    "E1003": {
        "id": "E1003",
        "name": "Mei Lin",
        "department": "Finance",
        "role": "Financial Analyst",
        "email": "mei.lin@example.com",
        "location": "Singapore",
        "manager": "K. Rao",
    },
}

# In-memory ticket store
_TICKETS: dict[str, dict[str, Any]] = {}


# Tool implementations

def create_ticket(title: str, description: str = "", priority: str = "medium") -> dict[str, Any]:
    """Create a support/IT ticket and return its details."""
    priority = (priority or "medium").lower()
    if priority not in {"low", "medium", "high", "urgent"}:
        priority = "medium"
    ticket_id = "TKT-" + "".join(random.choices(string.digits, k=6))
    ticket = {
        "ticket_id": ticket_id,
        "title": title,
        "description": description,
        "priority": priority,
        "status": "open",
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    _TICKETS[ticket_id] = ticket
    return ticket


def fetch_employee(employee_id: str = "", name: str = "") -> dict[str, Any]:
    """Look up an employee by id or (partial, case-insensitive) name."""
    if employee_id:
        emp = _EMPLOYEES.get(employee_id.upper())
        if emp:
            return emp
        return {"error": f"No employee found with id '{employee_id}'."}

    if name:
        matches = [
            e for e in _EMPLOYEES.values() if name.lower() in e["name"].lower()
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return {
                "error": "Multiple employees matched; please refine.",
                "candidates": [{"id": e["id"], "name": e["name"]} for e in matches],
            }
        return {"error": f"No employee found matching name '{name}'."}

    return {"error": "Provide either employee_id or name."}


def generate_report(report_type: str, period: str = "current_month") -> dict[str, Any]:
    """Generate a small business report from mock metrics."""
    report_type = (report_type or "").lower()
    rng = random.Random(f"{report_type}:{period}")

    if report_type == "sales":
        metrics = {
            "total_revenue_usd": rng.randint(80_000, 250_000),
            "deals_closed": rng.randint(10, 60),
            "new_customers": rng.randint(5, 30),
        }
    elif report_type == "headcount":
        metrics = {
            "total_employees": len(_EMPLOYEES),
            "engineering": 1,
            "sales": 1,
            "finance": 1,
        }
    elif report_type == "tickets":
        metrics = {
            "open_tickets": sum(t["status"] == "open" for t in _TICKETS.values()),
            "total_tickets": len(_TICKETS),
        }
    else:
        return {
            "error": f"Unknown report_type '{report_type}'.",
            "supported": ["sales", "headcount", "tickets"],
        }

    return {
        "report_type": report_type,
        "period": period,
        "generated_at": date.today().isoformat(),
        "metrics": metrics,
    }


# Registry + schema for the LLM

TOOL_REGISTRY = {
    "create_ticket": create_ticket,
    "fetch_employee": fetch_employee,
    "generate_report": generate_report,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create a support/IT/HR ticket in the ticketing system.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short ticket title."},
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the issue or request.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Ticket priority.",
                    },
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_employee",
            "description": "Fetch employee/customer information by id or name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                        "description": "Employee id, e.g. E1001.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Full or partial employee name.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Generate a business report (sales, headcount, or tickets).",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_type": {
                        "type": "string",
                        "enum": ["sales", "headcount", "tickets"],
                        "description": "Type of report to generate.",
                    },
                    "period": {
                        "type": "string",
                        "description": "Reporting period, e.g. current_month, q1_2026.",
                    },
                },
                "required": ["report_type"],
            },
        },
    },
]
