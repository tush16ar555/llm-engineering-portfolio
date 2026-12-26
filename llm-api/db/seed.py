"""Create the schema and load deterministic synthetic data. Every name and amount is invented.

Usage: python -m db.seed     (uses ADMIN_DATABASE_URL; DROPS the billing and gateway schemas)
"""

import datetime as dt
import hashlib
import os
import random
from decimal import Decimal
from pathlib import Path

import psycopg
from psycopg import sql

# Public demo credentials for local synthetic data only.
DEMO_KEYS = [
    # tenant, label, key, scopes, requests per minute
    (1, "tenant1-full", "demo-tenant1-full", ["read", "write"], 600),
    (1, "tenant1-readonly", "demo-tenant1-readonly", ["read"], 600),
    (1, "tenant1-slow", "demo-tenant1-slow", ["read"], 5),
    (1, "tenant1-bench", "demo-tenant1-bench", ["read"], 100_000_000),
    (2, "tenant2-full", "demo-tenant2-full", ["read", "write"], 600),
]
FIRST = ["Amberline", "Bluepeak", "Cedarwick", "Dunmore", "Eastgrove", "Fernhollow", "Glasswater",
         "Hartwell", "Ironvale", "Juniper Bay", "Kestrel", "Larkfield", "Marrowstone", "Northmere",
         "Oakhurst", "Pinecrest", "Quillfeather", "Ravenscar", "Silverbrook", "Thornbury"]
SECOND = {1: ["Logistics", "Foods"], 2: ["Textiles", "Analytics"]}
PLANS = {"starter": (400, "0.050"), "growth": (1200, "0.040"), "enterprise": (3500, "0.030")}


def months(n: int, last: dt.date) -> list[dt.date]:
    out, y, m = [], last.year, last.month
    for _ in range(n):
        out.append(dt.date(y, m, 1))
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return out[::-1]


def build() -> dict[str, list[tuple]]:
    rng = random.Random(20261215)
    rows = {"customers": [], "invoices": [], "invoice_lines": [], "service_requests": []}
    cid = iid = lid = 0
    for tenant, suffixes in SECOND.items():
        for first in FIRST:
            for suffix in suffixes:
                cid += 1
                plan = rng.choice(list(PLANS))
                fee, rate = PLANS[plan]
                rows["customers"].append((cid, tenant, f"{first} {suffix}", plan))
                usage = rng.randint(8_000, 60_000)
                payer = rng.choices(["good", "partial", "late"], [70, 15, 15])[0]
                for month in months(12, dt.date(2026, 11, 1)):
                    iid += 1
                    usage = max(1_000, int(usage * rng.uniform(0.85, 1.2)))
                    lines = [("platform_fee", 1, Decimal(fee)),
                             ("usage", usage, (usage * Decimal(rate)).quantize(Decimal("0.01")))]
                    if rng.random() < 0.15:
                        lines.append(("overage", usage // 10, (usage // 10 * Decimal("0.08")).quantize(Decimal("0.01"))))
                    if rng.random() < 0.10:
                        lines.append(("credit", 1, Decimal(-rng.randint(50, 250))))
                    total = sum(a for *_, a in lines)
                    issued = (month + dt.timedelta(days=32)).replace(day=1)
                    due = issued + dt.timedelta(days=30 if month.month % 2 else 14)
                    recent = month >= dt.date(2026, 9, 1)
                    paid = total
                    if recent and payer == "late":
                        paid = Decimal(0)
                    elif recent and payer == "partial":
                        paid = (total / 2).quantize(Decimal("0.01"))
                    elif month == dt.date(2026, 11, 1):
                        paid = Decimal(0) if rng.random() < 0.5 else total
                    rows["invoices"].append((iid, tenant, cid, f"INV-{month:%y%m}-{cid:03d}",
                                             month, issued, due, total, paid))
                    for kind, qty, amount in lines:
                        lid += 1
                        rows["invoice_lines"].append((lid, tenant, iid, kind, qty, amount))
                for _ in range(rng.randint(0, 3)):
                    cat = rng.choice(["billing_dispute", "payment_query", "contract_change"])
                    rows["service_requests"].append(
                        (tenant, cid, cat, rng.choice(["open", "closed"]),
                         {"billing_dispute": "Customer questions a usage charge",
                          "payment_query": "Customer asks how to apply a payment",
                          "contract_change": "Customer wants to change plan"}[cat],
                         dt.datetime(2026, rng.randint(6, 11), rng.randint(1, 28), 9, tzinfo=dt.UTC)))
    return rows


def main() -> None:
    rows = build()
    with psycopg.connect(os.environ["ADMIN_DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute(Path(__file__).with_name("schema.sql").read_text())
        password = os.environ.get("API_DB_PASSWORD")
        if password:
            cur.execute(sql.SQL("ALTER ROLE api_app PASSWORD {}").format(sql.Literal(password)))
        for table, cols in {
            "customers": "id, tenant_id, name, plan",
            "invoices": "id, tenant_id, customer_id, invoice_number, billing_month, issued_on, due_on, total, amount_paid",
            "invoice_lines": "id, tenant_id, invoice_id, charge_type, quantity, amount",
            "service_requests": "tenant_id, customer_id, category, status, summary, created_at",
        }.items():
            with cur.copy(f"COPY billing.{table} ({cols}) FROM STDIN") as copy:
                for row in rows[table]:
                    copy.write_row(row)
        cur.executemany(
            "INSERT INTO gateway.api_keys (tenant_id, label, key_sha256, scopes, rpm) VALUES (%s,%s,%s,%s,%s)",
            [(t, label, hashlib.sha256(k.encode()).hexdigest(), s, r) for t, label, k, s, r in DEMO_KEYS])
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    main()
