"""Original A2Z tables and vault transactions, shared by Neon and local SQLite."""
import hashlib
import hmac
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

import psycopg2
from dotenv import load_dotenv

load_dotenv()


@contextmanager
def database(write=False):
    url = os.getenv("DATABASE_URL")
    conn = psycopg2.connect(url) if url else sqlite3.connect(os.getenv("KART_DB", "kart.db"))
    cursor = conn.cursor()

    def query(sql, args=()):
        if not url:
            sql = sql.replace("%s", "?").replace("SERIAL", "INTEGER").replace(" FOR UPDATE", "")
        cursor.execute(sql, args)
        return cursor

    try:
        if write and not url:
            query("BEGIN IMMEDIATE")
        yield query
        conn.commit()
    finally:
        conn.close()


def schema(query):
    query('''CREATE TABLE IF NOT EXISTS Users (
        user_id SERIAL PRIMARY KEY, name TEXT, email TEXT UNIQUE,
        phone_no TEXT, password TEXT, vault REAL DEFAULT 0.0
    )''')

    query('''CREATE TABLE IF NOT EXISTS Items (
        item_id SERIAL PRIMARY KEY, item_name TEXT, specifications TEXT,
        ratings REAL, price REAL, image_url TEXT DEFAULT ''
    )''')

    query('''CREATE TABLE IF NOT EXISTS Orders (
        order_id SERIAL PRIMARY KEY, order_group_id TEXT DEFAULT '',
        customer_name TEXT, user_id INTEGER, item_id INTEGER, order_name TEXT,
        status TEXT, price REAL, quantity INTEGER DEFAULT 1, order_date TEXT DEFAULT ''
    )''')

    query('''CREATE TABLE IF NOT EXISTS App_Vault (
        id SERIAL PRIMARY KEY, total_amount REAL DEFAULT 0.0
    )''')
    query("INSERT INTO App_Vault (id, total_amount) VALUES (1, 0.0) ON CONFLICT (id) DO NOTHING")

    query('''CREATE TABLE IF NOT EXISTS Settings (
        setting_key TEXT UNIQUE, setting_value TEXT
    )''')
    query("""CREATE TABLE IF NOT EXISTS decisions (
        request_id TEXT PRIMARY KEY, user_id INTEGER, plan TEXT, outcome TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")


def initialize():
    with database(True) as query:
        schema(query)
        if not os.getenv("DATABASE_URL") and not query("SELECT 1 FROM items").fetchone():
            for name, price in [("Mechanical keyboard", 2400), ("USB-C hub", 1250), ("Wireless mouse", 850)]:
                query("INSERT INTO items(item_name,price) VALUES (%s,%s)", (name, price))


def password_hash(password, salt):
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 600000)
    return f"pbkdf2${salt}${key.hex()}"


def authenticate(email, password, register):
    with database(True) as query:
        if register:
            return query("""INSERT INTO users(name,email,password,vault)
                VALUES (%s,%s,%s,10000) ON CONFLICT(email) DO NOTHING RETURNING user_id""",
                (email.split("@")[0], email, password_hash(password, secrets.token_hex(16)))).fetchone()
        row = query("SELECT user_id,password FROM users WHERE email=%s", (email,)).fetchone()
        if not row or not row[1]:
            return None
        uid, stored = row
        legacy = not stored.startswith("pbkdf2$")
        candidate = password if legacy else password_hash(password, stored.split("$")[1])
        if not hmac.compare_digest(candidate.encode(), stored.encode()):
            return None
        if legacy:
            query("UPDATE users SET password=%s WHERE user_id=%s",
                  (password_hash(password, secrets.token_hex(16)), uid))
        return (uid,)


def purchase_cart(query, uid, item_id, quantity, quoted_price):
    item = query("SELECT item_name,price FROM items WHERE item_id=%s FOR UPDATE", (item_id,)).fetchone()
    if not item or item[1] != quoted_price:
        return "Price changed. Request a new quote."
    total = item[1] * quantity
    buyer = query("""UPDATE users SET vault=vault-%s WHERE user_id=%s AND vault >= %s
                     RETURNING name""", (total, uid, total)).fetchone()
    if not buyer:
        return "Insufficient balance."
    group = "ORD-" + secrets.token_hex(6).upper()
    query("UPDATE app_vault SET total_amount=total_amount+%s WHERE id=1", (total,))
    query("""INSERT INTO orders(customer_name,user_id,item_id,order_name,status,price,
             order_date,quantity,order_group_id) VALUES (%s,%s,%s,%s,'Processing',%s,%s,%s,%s)""",
          (buyer[0], uid, item_id, item[0], item[1], datetime.now().strftime("%Y-%m-%d %H:%M:%S"), quantity, group))
    return f"Placed {group} for ₹{total:g}."


def eligible(rows):
    cutoff = datetime.now() - timedelta(minutes=2)
    return bool(rows) and all(status == "Processing" and date and datetime.fromisoformat(date) >= cutoff
                              for status, date, price, quantity in rows)


def order_rows(query, uid, group, lock=False):
    sql = """SELECT status,order_date,price,quantity FROM orders
             WHERE user_id=%s AND order_group_id=%s"""
    return query(sql + (" FOR UPDATE" if lock else ""), (uid, group)).fetchall()


def cancel_order(query, uid, group):
    rows = order_rows(query, uid, group, lock=True)
    if not eligible(rows):
        return "Order unavailable for cancellation."
    refund = sum(price * quantity for _, _, price, quantity in rows)
    query("UPDATE users SET vault=vault+%s WHERE user_id=%s", (refund, uid))
    query("UPDATE app_vault SET total_amount=total_amount-%s WHERE id=1", (refund,))
    query("UPDATE orders SET status='Cancelled' WHERE user_id=%s AND order_group_id=%s", (uid, group))
    return f"Cancelled {group}. Refunded ₹{refund:g}."
