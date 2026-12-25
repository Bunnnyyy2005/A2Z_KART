"""Per-request MCP server. Identity comes exclusively from the authenticated session."""
from datetime import datetime, timedelta
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from backend_logic import database, eligible, order_rows, purchase_cart, cancel_order
from search import answer


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    tool: Literal["catalog", "balance", "orders", "buy", "cancel", "clarify"]
    item_id: PositiveInt | None = None
    question: str | None = None
    quantity: int = Field(default=1, ge=1, le=99)
    order_id: str | None = Field(default=None, pattern=r"^(ORD-[A-F0-9]{6}([A-F0-9]{6})?|[0-9]+)$")


class Result(BaseModel):
    message: str
    approval: bool = False
    price: float | None = None
    sources: list[int] = Field(default_factory=list)


def scoped_server(uid):
    server = FastMCP("A2Z Kart")

    @server.tool()
    def catalog(question: str = "") -> Result:
        with database() as query:
            rows = query("SELECT item_id,item_name,price,specifications FROM items ORDER BY item_id").fetchall()
        message, sources = answer(rows, question)
        return Result(message=message, sources=sources)

    @server.tool()
    def balance() -> Result:
        with database() as query:
            amount = query("SELECT vault FROM users WHERE user_id=%s", (uid,)).fetchone()[0]
            return Result(message=f"Available balance ₹{amount:g}.")

    @server.tool()
    def orders(order_id: str | None = None) -> Result:
        with database() as query:
            sql = "SELECT order_group_id,order_name,status,order_date FROM orders WHERE user_id=%s"
            args = [uid]
            if order_id:
                sql += " AND order_group_id=%s"
                args.append(order_id)
            rows = query(sql + " ORDER BY order_id DESC LIMIT 25", args)
            lines = []
            for group, name, status, date in rows:
                if status == "Processing" and date and datetime.fromisoformat(date) < datetime.now() - timedelta(minutes=2):
                    status = "Shipped"
                lines.append(f"{group} · {name} · {status}")
            return Result(message="\n".join(lines) or "No matching orders.")

    @server.tool()
    def buy(item_id: PositiveInt, quantity: Annotated[int, Field(ge=1, le=99)]) -> Result:
        with database() as query:
            row = query("SELECT item_name,price FROM items WHERE item_id=%s", (item_id,)).fetchone()
            if not row or row[1] <= 0:
                return Result(message="Item unavailable.")
            return Result(message=f"Buy {quantity} × {row[0]} (#{item_id}) for ₹{quantity * row[1]:g}?",
                          approval=True, price=row[1])

    @server.tool()
    def cancel(order_id: str) -> Result:
        with database() as query:
            if eligible(order_rows(query, uid, order_id)):
                return Result(message=f"Cancel {order_id} and refund the purchase?", approval=True)
            return Result(message="Order unavailable for cancellation.")

    return server


async def execute(uid, call):
    if call.tool == "clarify":
        return Result(message="Try ‘buy 2 of item 1’, ‘my orders’ or ‘cancel ORD-…’ with the exact ID.")
    args = call.model_dump(exclude={"tool"}, exclude_none=True)
    if call.tool != "buy":
        args.pop("quantity")
    _, structured = await scoped_server(uid).call_tool(call.tool, args)
    return Result.model_validate(structured)


def decide(uid, request_id, call, quote, approve):
    with database(True) as query:
        inserted = query("""INSERT INTO decisions(request_id,user_id,plan,outcome)
            VALUES (%s,%s,%s,'Pending') ON CONFLICT DO NOTHING RETURNING request_id""",
            (request_id, uid, call.model_dump_json())).fetchone()
        if not inserted:
            return "Already handled."
        message = "Declined."
        if approve and quote.approval:
            if call.tool == "buy":
                message = purchase_cart(query, uid, call.item_id, call.quantity, quote.price)
            elif call.tool == "cancel":
                message = cancel_order(query, uid, call.order_id)
        query("UPDATE decisions SET outcome=%s WHERE request_id=%s", (message, request_id))
        return message
