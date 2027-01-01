"""Run python main.py once after catalog import, then uvicorn main:app."""
import hashlib
import json
from time import perf_counter
from datetime import datetime, timezone
from backend import insights
import os
import secrets
from functools import lru_cache
from queue import LifoQueue, Empty, Full
from fastapi.middleware.gzip import GZipMiddleware
from decimal import Decimal
from pathlib import Path
from typing import Literal

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPBearer
from pwdlib import PasswordHash
from pydantic import BaseModel, ConfigDict, Field, SecretStr

load_dotenv(Path(__file__).with_name(".env"))
app = FastAPI(title="A2Z KART", version="2.0.0")
passwords = PasswordHash.recommended()
bearer = HTTPBearer()


app.add_middleware(GZipMiddleware,minimum_size=2048,compresslevel=4)
idle = LifoQueue(maxsize=4)


def database():
    # Reuse idle TLS connections. Only retry setup, never replay a commerce operation.
    try:
        conn = idle.get_nowait()
    except Empty:
        conn = None
    if conn is not None:
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL search_path TO kart_v2")
        except psycopg2.Error:
            conn.close()
            conn = None
    if conn is None:
        conn = psycopg2.connect(os.environ["DATABASE_URL"],connect_timeout=12)
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL search_path TO kart_v2")
        except Exception:
            conn.close()
            raise
    try:
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur
    finally:
        if not conn.closed and conn.get_transaction_status()==psycopg2.extensions.TRANSACTION_STATUS_IDLE:
            try:
                idle.put_nowait(conn)
            except Full:
                conn.close()
        else:
            conn.close()


db = Depends(database, scope="function")


def setup(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            name text NOT NULL, email text UNIQUE NOT NULL, phone_no text,
            password_hash text NOT NULL, vault numeric(16,2) NOT NULL CHECK(vault>=0)
        );
        CREATE TABLE IF NOT EXISTS sessions (
            digest text PRIMARY KEY, user_id bigint NOT NULL REFERENCES users,
            expires timestamptz NOT NULL DEFAULT now()+interval '24 hours',
            claimed boolean NOT NULL DEFAULT false
        );
        CREATE TABLE IF NOT EXISTS cart (
            user_id bigint REFERENCES users, asin varchar(10) REFERENCES products,
            quantity integer NOT NULL CHECK(quantity BETWEEN 1 AND 999),
            PRIMARY KEY(user_id,asin)
        );
        CREATE TABLE IF NOT EXISTS app_vault (
            id int PRIMARY KEY CHECK(id=1), total numeric(16,2) NOT NULL CHECK(total>=0)
        );
        INSERT INTO app_vault VALUES(1,0) ON CONFLICT DO NOTHING;
        CREATE TABLE IF NOT EXISTS orders (
            order_id text PRIMARY KEY, user_id bigint NOT NULL REFERENCES users,
            total numeric(16,2) NOT NULL CHECK(total>0),
            created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
            cancelled_at timestamptz
        );
        CREATE INDEX IF NOT EXISTS order_history ON orders(user_id,created_at DESC);
        CREATE TABLE IF NOT EXISTS order_items (
            order_id text REFERENCES orders, asin varchar(10) REFERENCES products,
            name text NOT NULL, price_inr numeric(12,2) NOT NULL,
            quantity int NOT NULL CHECK(quantity>0), PRIMARY KEY(order_id,asin)
        );
    """)


@app.get("/health")
def health():
    """Check that the API process is running."""
    return {"status": "ok"}


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Confirm(Input):
    password: SecretStr = Field(min_length=1, max_length=256)


class Login(Confirm):
    email: str = Field(pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$", max_length=254)


class Register(Login):
    password: SecretStr = Field(min_length=8, max_length=256)
    name: str = Field(pattern=r"\S", max_length=100)
    phone_no: str | None = Field(None, max_length=25)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def session(cur, uid):
    token = secrets.token_urlsafe(32)
    cur.execute("INSERT INTO sessions(digest,user_id) VALUES(%s,%s) RETURNING expires",
                (digest(token), uid))
    return {"access_token": token, "token_type": "bearer", **cur.fetchone()}


def current(auth=Depends(bearer), cur=db):
    cur.execute("""SELECT s.digest,s.claimed,u.id,u.name,u.email,u.phone_no,u.vault
                   FROM sessions s JOIN users u ON u.id=s.user_id
                   WHERE digest=%s AND expires>now()""", (digest(auth.credentials),))
    user = cur.fetchone()
    if not user:
        raise HTTPException(401, "Sign in again")
    return user


account = Depends(current)


@app.post("/auth/register", status_code=201)
def register(data: Register, cur=db):
    balance = Decimal(1_000_000 + secrets.randbelow(4_000_001)) / 100
    cur.execute("""INSERT INTO users(name,email,phone_no,password_hash,vault)
                   VALUES(%s,%s,%s,%s,%s) ON CONFLICT(email) DO NOTHING RETURNING id""",
                (data.name.strip(), data.email.lower(), data.phone_no,
                 passwords.hash(data.password.get_secret_value()), balance))
    row = cur.fetchone()
    if not row:
        raise HTTPException(409, "Email already registered")
    return session(cur, row["id"])


@app.post("/auth/login")
def login(data: Login, cur=db):
    cur.execute("SELECT id,password_hash FROM users WHERE email=%s", (data.email.lower(),))
    row = cur.fetchone()
    if not row or not passwords.verify(data.password.get_secret_value(), row["password_hash"]):
        raise HTTPException(401, "Invalid credentials")
    return session(cur, row["id"])


@app.get("/auth/me")
def profile(user=account):
    return {k: v for k, v in user.items() if k != "digest"}


@app.post("/auth/logout")
def logout(user=account, cur=db):
    cur.execute("DELETE FROM sessions WHERE digest=%s", (user["digest"],))
    return {"signed_out": True}


@app.get("/categories")
def categories(cur=db):
    cur.execute("SELECT * FROM categories ORDER BY parent_id NULLS FIRST,name")
    return cur.fetchall()


@app.get("/products")
def products(q: str = Query("", max_length=150), category_id: int | None = None,
             brand: str = "", color: str = "", material: str = "",
             min_price: Decimal = Query(0, ge=0), max_price: Decimal | None = Query(None, ge=0),
             min_rating: float | None = Query(None, ge=0, le=5),
             sort: Literal["price", "price_desc", "rating"] = "price",
             limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0), cur=db):
    if max_price is not None and min_price > max_price:
        raise HTTPException(422, "Invalid price range")
    conditions, args = ["price_inr >= %s"], [min_price]
    for value, clause in [
        (q.strip() or None, "to_tsvector('simple',name) @@ plainto_tsquery('simple',%s)"),
        (category_id, """category_id IN (WITH RECURSIVE tree AS (
            SELECT id FROM categories WHERE id=%s UNION ALL
            SELECT c.id FROM categories c JOIN tree ON c.parent_id=tree.id) SELECT id FROM tree)"""),
        (max_price, "price_inr <= %s"),
        (min_rating, "(metadata->>'rating')::numeric >= %s"),
        (brand.strip().lower() or None, "lower(metadata->'title_attributes'->>'brand')=%s"),
        (color.strip().lower() or None, "metadata->'color_terms' ? %s"),
        (material.strip().lower() or None, "metadata->'title_attributes'->'material_terms' ? %s"),
    ]:
        if value is not None:
            conditions.append(clause)
            args.append(value)
    order = {"price": "price_inr", "price_desc": "price_inr DESC",
             "rating": "(metadata->>'rating')::numeric DESC NULLS LAST"}[sort]
    cur.execute(f"""SELECT * FROM products WHERE {' AND '.join(conditions)}
                    ORDER BY {order}, asin LIMIT %s OFFSET %s""", args + [limit+1, offset])
    rows = [checked_specs(p) for p in cur.fetchall()]
    return {"items": rows[:limit], "next_offset": offset+limit if len(rows)>limit else None}


@app.get("/products/{asin}")
def product(asin: str, cur=db):
    cur.execute("SELECT * FROM products WHERE asin=%s", (asin,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(404, "Product not found")
    cur.execute("""SELECT kind,reason,related_asin FROM product_relationships
                   WHERE asin=%s ORDER BY kind,related_asin""", (asin,))
    return {**checked_specs(row), "related": cur.fetchall()}


@app.get("/wallet")
def wallet(user=account):
    return {"balance_inr": user["vault"], "recharge_available": not user["claimed"]}


@app.post("/wallet/recharge")
def recharge(user=account, cur=db):
    """Claim the demo reward once per login session."""
    cur.execute("UPDATE sessions SET claimed=true WHERE digest=%s AND NOT claimed", (user["digest"],))
    if not cur.rowcount:
        raise HTTPException(409, "Session reward already claimed")
    cur.execute("UPDATE users SET vault=vault+10000 WHERE id=%s RETURNING vault AS balance_inr",
                (user["id"],))
    return cur.fetchone()


class Quantity(Input):
    quantity: int = Field(strict=True, ge=1, le=999)


def lock_user(cur, user, confirmation=None):
    """Serialize cart changes, checkout and refunds for this customer."""
    cur.execute("SELECT vault,password_hash FROM users WHERE id=%s FOR UPDATE", (user["id"],))
    row = cur.fetchone()
    if confirmation and not passwords.verify(confirmation.password.get_secret_value(), row["password_hash"]):
        raise HTTPException(403, "Incorrect confirmation password")
    return row["vault"]


@app.get("/cart")
def cart(user=account, cur=db):
    cur.execute("""SELECT asin,name,image_url,price_inr,quantity,quantity*price_inr AS subtotal
                   FROM cart JOIN products USING(asin) WHERE user_id=%s ORDER BY asin""", (user["id"],))
    items = cur.fetchall()
    return {"items": items, "total": sum(i["subtotal"] for i in items)}


@app.post("/cart/{asin}")
def add(asin: str, data: Quantity, user=account, cur=db):
    lock_user(cur, user)
    cur.execute("""INSERT INTO cart SELECT %s,asin,%s FROM products WHERE asin=%s
                   ON CONFLICT(user_id,asin) DO UPDATE SET quantity=cart.quantity+excluded.quantity
                   WHERE cart.quantity+excluded.quantity<=999""", (user["id"], data.quantity, asin))
    if not cur.rowcount:
        product(asin, cur)
        raise HTTPException(409, "Quantity exceeds 999")
    return cart(user, cur)


@app.put("/cart/{asin}")
def update(asin: str, data: Quantity, user=account, cur=db):
    lock_user(cur, user)
    cur.execute("UPDATE cart SET quantity=%s WHERE user_id=%s AND asin=%s",
                (data.quantity, user["id"], asin))
    if not cur.rowcount:
        raise HTTPException(404, "Cart item not found")
    return cart(user, cur)


@app.delete("/cart")
@app.delete("/cart/{asin}")
def remove(asin: str | None = None, user=account, cur=db):
    lock_user(cur, user)
    cur.execute("DELETE FROM cart WHERE user_id=%s AND (%s IS NULL OR asin=%s)",
                (user["id"], asin, asin))
    return cart(user, cur)


# Derive shipping at read time so a sleeping web server needs no background job.
ORDER_SQL = """SELECT *, created_at+interval '2 minutes' AS cancel_until,
    CASE WHEN cancelled_at IS NOT NULL THEN 'Cancelled'
         WHEN clock_timestamp()>created_at+interval '2 minutes' THEN 'Shipped'
         ELSE 'Processing' END AS status FROM orders WHERE user_id=%s"""


@app.get("/orders")
def orders(limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0), user=account, cur=db):
    cur.execute(ORDER_SQL+" ORDER BY created_at DESC LIMIT %s OFFSET %s", (user["id"], limit, offset))
    return cur.fetchall()


@app.get("/orders/{order_id}")
def order(order_id: str, user=account, cur=db):
    cur.execute(ORDER_SQL+" AND order_id=%s", (user["id"], order_id))
    row = cur.fetchone()
    if not row:
        raise HTTPException(404, "Order not found")
    cur.execute("SELECT * FROM order_items WHERE order_id=%s ORDER BY asin", (order_id,))
    return {**row, "items": cur.fetchall()}


def transfer(cur, uid, debit):
    cur.execute("UPDATE users SET vault=vault-%s WHERE id=%s", (debit, uid))
    cur.execute("UPDATE app_vault SET total=total+%s WHERE id=1", (debit,))
    if not cur.rowcount:
        raise HTTPException(503, "App vault unavailable")


@app.post("/orders", status_code=201)
def checkout(data: Confirm, user=account, cur=db):
    balance = lock_user(cur, user, data)
    basket = cart(user, cur)
    if not basket["items"]:
        raise HTTPException(409, "Empty cart")
    if balance < basket["total"]:
        raise HTTPException(409, "Insufficient balance")
    oid = "ORD-" + secrets.token_hex(8).upper()
    transfer(cur, user["id"], basket["total"])
    cur.execute("INSERT INTO orders(order_id,user_id,total) VALUES(%s,%s,%s)",
                (oid, user["id"], basket["total"]))
    from psycopg2.extras import execute_values
    execute_values(cur, "INSERT INTO order_items VALUES %s",
                   [(oid,i["asin"],i["name"],i["price_inr"],i["quantity"]) for i in basket["items"]])
    cur.execute("DELETE FROM cart WHERE user_id=%s", (user["id"],))
    return order(oid, user, cur)


@app.post("/orders/{order_id}/cancel")
def cancel(order_id: str, data: Confirm, user=account, cur=db):
    lock_user(cur, user, data)
    cur.execute("""UPDATE orders SET cancelled_at=clock_timestamp()
                   WHERE order_id=%s AND user_id=%s AND cancelled_at IS NULL
                   AND clock_timestamp()<=created_at+interval '2 minutes' RETURNING total""",
                (order_id, user["id"]))
    row = cur.fetchone()
    if not row:
        existing = order(order_id, user, cur)
        raise HTTPException(409, "Cannot cancel: "+existing["status"])
    transfer(cur, user["id"], -row["total"])
    return order(order_id, user, cur)


from fastapi import Header, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.agent import Message, respond, checked_specs

STATIC = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


def admin(x_admin_key: str = Header("")):
    key = os.getenv("ADMIN_KEY")
    if not key or not secrets.compare_digest(key.encode(), x_admin_key.encode()):
        raise HTTPException(403, "Invalid administrator key")


@lru_cache(maxsize=16)
def cached_report(path,modified):
    return json.loads(path.read_text(encoding="utf8"))


def report(name):
    try:
        path = insights.DATA/name
        return cached_report(path,path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


@app.get("/analytics/synthetic")
def simulated(response: Response, months: Literal["0","3","6","12"]="0"):
    response.headers["Cache-Control"] = "no-store"
    snapshot = (report("reports/analytics.json") or {}).get(months)
    models = {name:report(f"reports/{name}.json") for name in ("retail","grocery")}
    for name in ("balanced","session","discovery","journeys"):
        folder = "reports" if name=="balanced" else "experiments/ranking_trials"
        candidate = report(f"{folder}/{name}.json")
        if candidate and (name=="journeys" or candidate.get("promote")):
            models["journeys"] = candidate
            break
    return dict(business=snapshot,models=models,evaluation=report("reports/agent.json"),
                regression=report("reports/outage.json"))


@app.get("/admin/analytics/real",dependencies=[Depends(admin)])
def live(response: Response, months: Literal["0","3","6","12"]="0",cur=db):
    from backend import agent
    response.headers["Cache-Control"] = "private, no-store"
    business = insights.real(cur,int(months))
    business["activity"].update(cooldowns=agent.cooldowns(),models=agent.MODELS,key_count=len(agent.KEYS))
    return dict(business=business,updated=datetime.now(timezone.utc))


@app.post("/admin/diagnostics/groq", dependencies=[Depends(admin)])
def groq_check():
    """Fixed, non-mutating provider probe. Never return raw errors or customer context."""
    from backend import agent
    metrics = {}
    token = insights.usage.set(metrics)
    try:
        plan = agent.groq_plan(Message(text="Find Dell laptops below 60000 rupees"))
        return {"action":plan.action,"metrics":metrics}
    except agent.APIStatusError as exc:
        import re
        ray = exc.response.headers.get("cf-ray","")
        info = {}
        if exc.status_code==403:
            # This probe only sends the fixed prompt above. Redact identifiers and URLs.
            try:
                error = exc.response.json().get("error",{})
                message = error.get("message","") if isinstance(error,dict) else str(error)
                code = error.get("code","") if isinstance(error,dict) else ""
            except (ValueError,AttributeError):
                message,code = exc.response.text,""
            message = re.sub(r"https?://\S+|[\w.-]*@\S+|[\w.-]{20,}|\d+(?:\.\d+)+","[redacted]",message)
            info = {"reason":message[:180],"code":str(code)[:40]} if "<" not in message else {"reason":"HTML access denial"}
        return {"status":exc.status_code,"edge":ray.split("-")[-1][:3] if "-" in ray else None,
                "metrics":metrics,**info}
    except Exception as exc:
        return {"error":type(exc).__name__,"metrics":metrics}
    finally:
        insights.usage.reset(token)


@app.get("/admin/{section}", dependencies=[Depends(admin)])
def dashboard(section: Literal["products", "orders", "customers"], q: str = Query("", max_length=120),
              offset: int = Query(0, ge=0), cur=db):
    statements = {
        "products": "SELECT asin,name,price_inr,mrp_inr,image_url,category_id FROM products WHERE name ILIKE %s OR asin ILIKE %s ORDER BY asin",
        "customers": "SELECT id,name,email,phone_no,vault FROM users WHERE name ILIKE %s OR email ILIKE %s ORDER BY id DESC",
        "orders": ORDER_SQL.replace("user_id=%s", "order_id ILIKE %s OR user_id::text ILIKE %s")+" ORDER BY created_at DESC",
    }
    cur.execute(statements[section]+" LIMIT 26 OFFSET %s", ("%"+q+"%", "%"+q+"%", offset))
    rows = cur.fetchall()
    return {"items": rows[:25], "more": len(rows)>25}


class EditProduct(Input):
    name: str = Field(pattern=r"\S", max_length=1000)
    price_inr: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    category_id: int


@app.put("/admin/products/{asin}", dependencies=[Depends(admin)])
def edit_product(asin: str, data: EditProduct, cur=db):
    cur.execute("""UPDATE products SET name=%s,price_inr=%s,category_id=%s
                   WHERE asin=%s AND (mrp_inr IS NULL OR mrp_inr>=%s)
                   AND EXISTS(SELECT 1 FROM categories WHERE id=%s) RETURNING asin""",
                (data.name.strip(), data.price_inr, data.category_id, asin, data.price_inr, data.category_id))
    if not cur.rowcount:
        raise HTTPException(422, "Check product, category and maximum retail price")
    return {"asin": asin}


@app.post("/assistant")
def assistant(message: Message, user=account, cur=db):
    start = perf_counter()
    usage = {}
    token = insights.usage.set(usage)
    result = {}
    try:
        # Cart operations read the items first. Skip this round trip for other turns.
        class Basket(dict):
            def __missing__(self,key):
                if key not in ("items","total"):
                    raise KeyError(key)
                self.update(cart(user,cur))
                return self[key]
        result = respond(message, cur, user["id"], Basket())
        return result
    finally:
        # Bounded operational counters only. No user IDs, messages or product details.
        insights.usage.reset(token)
        trace = result.get("trace",{})
        insights.record((perf_counter()-start)*1000,trace,result.get("ranking"),usage)


class Selection(Quantity):
    asins: list[str] = Field(min_length=1, max_length=6)


@app.post("/cart")
def add_selection(data: Selection, user=account, cur=db):
    """Add all confirmed lines together or roll back the entire selection."""
    lock_user(cur, user)
    ids = list(dict.fromkeys(data.asins))
    cur.execute("""INSERT INTO cart SELECT %s,asin,%s FROM products WHERE asin=ANY(%s)
                   ON CONFLICT(user_id,asin) DO UPDATE SET quantity=cart.quantity+excluded.quantity
                   WHERE cart.quantity+excluded.quantity<=999""", (user["id"],data.quantity,ids))
    if cur.rowcount != len(ids):
        raise HTTPException(409, "Check product availability and quantities. Nothing added.")
    return cart(user, cur)


if __name__ == "__main__":
    for cursor in database():
        setup(cursor)
    print("V2 commerce tables ready")
