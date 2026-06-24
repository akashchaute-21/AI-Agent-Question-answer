"""Unit tests for the mock business tools (no network required)."""
from app import tools


def test_fetch_employee_by_id():
    emp = tools.fetch_employee(employee_id="E1001")
    assert emp["name"] == "Asha Verma"
    assert emp["department"] == "Engineering"


def test_fetch_employee_unknown():
    res = tools.fetch_employee(employee_id="E9999")
    assert "error" in res


def test_create_ticket_returns_id_and_defaults():
    ticket = tools.create_ticket(title="VPN down", priority="urgent")
    assert ticket["ticket_id"].startswith("TKT-")
    assert ticket["priority"] == "urgent"
    assert ticket["status"] == "open"


def test_generate_report_unknown_type():
    res = tools.generate_report(report_type="weather")
    assert "error" in res
    assert "sales" in res["supported"]
    