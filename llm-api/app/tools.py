"""The operations a model may ask for. Each is a typed argument model plus fixed, parameterised SQL.

The model never writes SQL and never sees or chooses the tenant: the tenant comes from the API key
and PostgreSQL row-level security enforces it.
"""

import datetime as dt
from decimal import Decimal
from typing import Annotated, Literal

from psycopg import AsyncConnection
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Month = Annotated[str, Field(pattern=r"^20\d\d-(0[1-9]|1[0-2])$")]
Category = Literal["billing_dispute", "payment_query", "contract_change", "other"]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetInvoice(Args):
    tool: Literal["get_invoice"]
    invoice_number: str


class ListInvoices(Args):
    tool: Literal["list_invoices"]
    customer: str
    status: Literal["any", "paid", "unpaid", "overdue"]


class GetAccountBalance(Args):
    tool: Literal["get_account_balance"]
    customer: str


class ExplainInvoiceChange(Args):
    tool: Literal["explain_invoice_change"]
    customer: str
    month: Month


class ListOverdueCustomers(Args):
    tool: Literal["list_overdue_customers"]
    limit: int = Field(ge=1, le=20)


class ListServiceRequests(Args):
    tool: Literal["list_service_requests"]
    customer: str
    status: Literal["any", "open", "closed"]


class OpenServiceRequest(Args):
    tool: Literal["open_service_request"]
    customer: str
    category: Category
    summary: str = Field(max_length=300)


class Unsupported(Args):
    tool: Literal["unsupported"]
    reason: str = Field(max_length=200)


Call = Annotated[
    GetInvoice | ListInvoices | GetAccountBalance | ExplainInvoiceChange | ListOverdueCustomers
    | ListServiceRequests | OpenServiceRequest | Unsupported,
    Field(discriminator="tool"),
]
CALL = TypeAdapter(Call)
WRITE_TOOLS = {"open_service_request"}


def plan_schema(exclude: str | None = None) -> dict:
    """JSON Schema for the planner's reply, in the subset hosted providers and llama.cpp all accept."""
    options = []
    for model in Call.__origin__.__args__:
        fields = model.model_json_schema()["properties"]
        if fields["tool"]["const"] == exclude:
            continue
        props = {}
        for name, field in fields.items():
            keep = {k: field[k] for k in ("type", "enum") if k in field}
            if "const" in field:
                keep = {"type": "string", "enum": [field["const"]]}
            props[name] = keep
        options.append({"type": "object", "properties": props,
                        "required": list(props), "additionalProperties": False})
    # Stating who was named before choosing a tool stops small models picking the all-customers tool.
    return {"type": "object", "properties": {"customer_named": {"type": "string"}, "call": {"anyOf": options}},
            "required": ["customer_named", "call"], "additionalProperties": False}


def jsonable(v):
    if isinstance(v, Decimal):
        return f"{v:.2f}"
    if isinstance(v, dt.datetime):
        return v.date().isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [jsonable(x) for x in v]
    return v


INVOICE = """i.invoice_number, to_char(i.billing_month, 'YYYY-MM') AS billing_month, i.due_on, i.total,
  i.total - i.amount_paid AS outstanding,
  CASE WHEN i.amount_paid >= i.total THEN 'paid' WHEN i.due_on < %(as_of)s THEN 'overdue' ELSE 'unpaid' END AS status"""


async def _all(conn: AsyncConnection, q: str, **p) -> list[dict]:
    return await (await conn.execute(q, p)).fetchall()


async def find_customer(conn: AsyncConnection, name: str) -> dict:
    """Exact match first, then a unique partial match. Never guesses between several."""
    pattern = "%" + name.strip().replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"
    rows = await _all(conn, """SELECT id, name, plan, lower(name) = lower(%(n)s) AS exact FROM billing.customers
                               WHERE name ILIKE %(p)s ORDER BY exact DESC, name LIMIT 6""", n=name.strip(), p=pattern)
    if not name.strip() or not rows:
        return {"status": "customer_not_found", "searched_for": name}
    if rows[0]["exact"] or len(rows) == 1:
        return {"status": "ok", **rows[0]}
    return {"status": "customer_ambiguous", "searched_for": name, "matches": [r["name"] for r in rows]}


async def execute(conn: AsyncConnection, call: BaseModel, as_of: dt.date) -> dict:
    """Run a read tool. `conn` must already be scoped to the tenant."""
    if isinstance(call, GetInvoice):
        rows = await _all(conn, f"""SELECT c.name AS customer, {INVOICE}, i.id FROM billing.invoices i
            JOIN billing.customers c ON c.id = i.customer_id WHERE i.invoice_number = upper(%(n)s)""",
            n=call.invoice_number.strip(), as_of=as_of)
        if not rows:
            return {"status": "invoice_not_found", "searched_for": call.invoice_number}
        inv = rows[0]
        lines = await _all(conn, """SELECT charge_type, quantity, amount FROM billing.invoice_lines
                                    WHERE invoice_id = %(i)s ORDER BY id""", i=inv.pop("id"))
        return jsonable({"status": "ok", "invoice": inv, "lines": lines})

    if isinstance(call, ListOverdueCustomers):
        rows = await _all(conn, """SELECT c.name AS customer, sum(i.total - i.amount_paid) AS overdue,
              count(*) AS invoices FROM billing.invoices i JOIN billing.customers c ON c.id = i.customer_id
            WHERE i.amount_paid < i.total AND i.due_on < %(as_of)s
            GROUP BY c.name ORDER BY overdue DESC, c.name LIMIT %(l)s""", as_of=as_of, l=call.limit)
        return jsonable({"status": "ok", "as_of": as_of, "customers": rows})

    cust = await find_customer(conn, call.customer)
    if cust["status"] != "ok":
        return cust
    cid, head = cust["id"], {"status": "ok", "customer": cust["name"]}

    if isinstance(call, GetAccountBalance):
        [row] = await _all(conn, """SELECT coalesce(sum(total - amount_paid), 0) AS outstanding,
              coalesce(sum(total - amount_paid) FILTER (WHERE due_on < %(as_of)s), 0) AS overdue,
              count(*) FILTER (WHERE amount_paid < total) AS open_invoices
            FROM billing.invoices WHERE customer_id = %(c)s""", c=cid, as_of=as_of)
        return jsonable({**head, "plan": cust["plan"], "as_of": as_of, **row})

    if isinstance(call, ListInvoices):
        rows = await _all(conn, f"""SELECT * FROM (SELECT {INVOICE} FROM billing.invoices i
              WHERE i.customer_id = %(c)s) x
            WHERE %(s)s = 'any' OR x.status = %(s)s OR (%(s)s = 'unpaid' AND x.status = 'overdue')
            ORDER BY billing_month DESC LIMIT 12""", c=cid, s=call.status, as_of=as_of)
        return jsonable({**head, "filter": call.status, "invoices": rows})

    if isinstance(call, ExplainInvoiceChange):
        month = dt.date.fromisoformat(call.month + "-01")
        previous = (month - dt.timedelta(days=1)).replace(day=1)
        rows = await _all(conn, """SELECT l.charge_type,
              coalesce(sum(l.amount) FILTER (WHERE i.billing_month = %(p)s), 0) AS previous,
              coalesce(sum(l.amount) FILTER (WHERE i.billing_month = %(m)s), 0) AS current,
              count(*) FILTER (WHERE i.billing_month = %(p)s) AS n_prev,
              count(*) FILTER (WHERE i.billing_month = %(m)s) AS n_cur
            FROM billing.invoice_lines l JOIN billing.invoices i ON i.id = l.invoice_id
            WHERE i.customer_id = %(c)s AND i.billing_month IN (%(p)s, %(m)s)
            GROUP BY l.charge_type""", c=cid, m=month, p=previous)
        if not any(r["n_prev"] for r in rows) or not any(r["n_cur"] for r in rows):
            return {"status": "no_invoice_pair", "customer": cust["name"], "month": call.month,
                    "previous_month": f"{previous:%Y-%m}"}
        lines = sorted(({"charge_type": r["charge_type"], "previous": r["previous"], "current": r["current"],
                         "change": r["current"] - r["previous"]} for r in rows), key=lambda r: -abs(r["change"]))
        prev, cur = (sum(r[k] for r in rows) for k in ("previous", "current"))
        return jsonable({**head, "month": call.month, "previous_month": f"{previous:%Y-%m}",
                         "previous_total": prev, "current_total": cur, "change": cur - prev, "by_charge": lines})

    if isinstance(call, ListServiceRequests):
        rows = await _all(conn, """SELECT id, category, status, summary, created_at AS opened_on
            FROM billing.service_requests WHERE customer_id = %(c)s AND (%(s)s = 'any' OR status = %(s)s)
            ORDER BY created_at DESC, id DESC LIMIT 20""", c=cid, s=call.status)
        return jsonable({**head, "filter": call.status, "service_requests": rows})

    raise ValueError(f"{call.tool} is not a read tool")


def render(call: BaseModel, d: dict) -> str:
    """Plain factual wording, used when there is nothing to phrase or the model's phrasing fails the check."""
    match d["status"]:
        case "customer_not_found":
            return f"No customer matches \"{d['searched_for']}\"."
        case "customer_ambiguous":
            return "Several customers match. Which one: " + ", ".join(d["matches"]) + "?"
        case "invoice_not_found":
            return f"No invoice {d['searched_for']} was found."
        case "no_invoice_pair":
            return f"{d['customer']} does not have invoices for both {d['previous_month']} and {d['month']}."
    match call.tool:
        case "get_invoice":
            i = d["invoice"]
            lines = "; ".join(f"{x['charge_type']} {x['amount']}" for x in d["lines"])
            return (f"Invoice {i['invoice_number']} for {i['customer']} ({i['billing_month']}) totals {i['total']}. "
                    f"Status: {i['status']}, outstanding {i['outstanding']}, due {i['due_on']}. Charges: {lines}.")
        case "get_account_balance":
            return (f"{d['customer']} has {d['outstanding']} outstanding across {d['open_invoices']} open invoices, "
                    f"of which {d['overdue']} is overdue as of {d['as_of']}.")
        case "list_invoices":
            if not d["invoices"]:
                return f"{d['customer']} has no matching invoices (filter: {d['filter']})."
            return f"{d['customer']} invoices ({d['filter']}): " + "; ".join(
                f"{i['invoice_number']} {i['total']} {i['status']}, outstanding {i['outstanding']}"
                for i in d["invoices"]) + "."
        case "explain_invoice_change":
            def moved(change: str) -> str:
                return "did not change" if float(change) == 0 else \
                    f"{'rose' if float(change) > 0 else 'fell'} by {change.lstrip('-')}"
            parts = "; ".join(f"{x['charge_type']} {moved(x['change'])} ({x['previous']} to {x['current']})"
                              for x in d["by_charge"])
            return (f"{d['customer']}'s bill {moved(d['change'])} between {d['previous_month']} and {d['month']} "
                    f"({d['previous_total']} to {d['current_total']}). By charge: {parts}.")
        case "list_overdue_customers":
            if not d["customers"]:
                return "No customers are overdue."
            return f"Largest overdue balances as of {d['as_of']}: " + "; ".join(
                f"{c['customer']} {c['overdue']}" for c in d["customers"]) + "."
        case "list_service_requests":
            if not d["service_requests"]:
                return f"{d['customer']} has no matching service requests (filter: {d['filter']})."
            return f"{d['customer']} service requests: " + "; ".join(
                f"#{s['id']} {s['category']} ({s['status']}): {s['summary']}" for s in d["service_requests"]) + "."
    raise ValueError(call.tool)
