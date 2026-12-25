"""Operator-only dashboard. Product changes never go through the model."""
import json
import os
import secrets
from collections import Counter, deque
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, HttpUrl
from backend_logic import database

router = APIRouter()


def authorize(key):
    expected = os.getenv("KART_ADMIN_KEY", "")
    if not expected or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(403, "Invalid operator key.")


class Product(BaseModel):
    item_id: int | None = Field(default=None, gt=0)
    name: str = Field(min_length=1, max_length=160)
    price: float = Field(gt=0, le=10000000, allow_inf_nan=False)
    specs: str = Field(max_length=2000)


@router.post("/admin/products")
def save(product: Product, x_admin_key: str = Header("")):
    authorize(x_admin_key)
    fields = (product.name, product.price, product.specs)
    with database(True) as query:
        if product.item_id:
            query("UPDATE items SET item_name=%s,price=%s,specifications=%s WHERE item_id=%s",
                  fields + (product.item_id,))
        else:
            query("INSERT INTO items(item_name,price,specifications) VALUES (%s,%s,%s)", fields)
    return {"saved": True}


@router.delete("/admin/products/{item_id}")
def remove(item_id: int, x_admin_key: str = Header("")):
    authorize(x_admin_key)
    with database(True) as query:
        query("DELETE FROM items WHERE item_id=%s", (item_id,))
    return {"removed": item_id}


class Settings(BaseModel):
    link: HttpUrl


@router.post("/admin/settings")
def settings(data: Settings, x_admin_key: str = Header("")):
    authorize(x_admin_key)
    if data.link.scheme != "https":
        raise HTTPException(422, "Use HTTPS.")
    with database(True) as query:
        query("""INSERT INTO settings(setting_key,setting_value) VALUES ('recharge_link',%s)
                 ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value""",
              (str(data.link),))
    return {"saved": True}


@router.get("/admin")
def dashboard(x_admin_key: str = Header("")):
    authorize(x_admin_key)
    path = Path(os.getenv("TRACE_FILE", "traces.jsonl"))
    traces = []
    if path.exists():
        with path.open(encoding="utf8") as log:
            for line in deque(log, 500):
                if line.endswith("\n"):
                    traces.append(json.loads(line))
    with database() as query:
        items = query("SELECT item_id,item_name,price,specifications FROM items ORDER BY item_id").fetchall()
        totals = query("SELECT status,count(*) FROM orders GROUP BY status").fetchall()
        users = query("SELECT count(*) FROM users").fetchone()[0]
        revenue = query("SELECT total_amount FROM app_vault WHERE id=1").fetchone()[0]
        accounts = query("SELECT user_id,name,vault FROM users ORDER BY user_id DESC LIMIT 20").fetchall()
        recent = query("SELECT order_group_id,order_name,status FROM orders ORDER BY order_id DESC LIMIT 20").fetchall()
        link = query("SELECT setting_value FROM settings WHERE setting_key='recharge_link'").fetchone()
        decisions = query("SELECT outcome,created_at FROM decisions ORDER BY created_at DESC LIMIT 10").fetchall()
    times = sorted(row["latency_ms"] for row in traces)
    drift = {}
    if len(traces) >= 40:
        counts = Counter(row.get("tool") for row in traces[-20:])
        counts.subtract(row.get("tool") for row in traces[-40:-20])
        drift = {key: value * 5 for key, value in counts.items() if key and abs(value) >= 5}
    return dict(items=items, users=users, orders=dict(totals), decisions=decisions,
                revenue=revenue, accounts=accounts, recent=recent, link=link[0] if link else "",
                requests=len(times), p95=times[(len(times)*95-1)//100] if times else None,
                latency=[row["latency_ms"] for row in traces[-60:]], drift=drift,
                routes=Counter(row.get("route", "error") for row in traces),
                tokens=sum(row["hosted_tokens"] for row in traces),
                errors=sum("error" in row for row in traces),
                spend=sum(row["cost_usd"] for row in traces))
