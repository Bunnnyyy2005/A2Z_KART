"""Build compact synthetic dashboard snapshots with python -m backend.insights."""
import json
import logging
import os
import sqlite3
from contextlib import closing
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from statistics import quantiles

DATA = Path(__file__).resolve().parents[1] / "data"
# Azure Linux App Service persists /home across restarts and ZIP deployments.
STORE = (Path("/home/data") if os.getenv("WEBSITE_SITE_NAME") else DATA/"reports")/"activity.sqlite3"
LIMIT = 2000
usage = ContextVar("assistant_usage",default=None)


def count(name):
    record = usage.get()
    if record is not None:
        key = "groq:"+name
        record[key] = record.get(key,0)+1


def measure(reply):
    record = usage.get()
    counts = getattr(reply,"usage",None)
    if record is not None and counts:
        for key,value in (("prompt",counts.prompt_tokens),("completion",counts.completion_tokens),
                          ("cached",getattr(getattr(counts,"prompt_tokens_details",None),"cached_tokens",0))):
            record[key] = record.get(key,0)+(value or 0)



def sum_counters(rows):
    counts = Counter()
    for row in rows:
        counts.update(row[6])
    return counts


def store():
    STORE.parent.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(STORE,timeout=.5)
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY, recorded TEXT DEFAULT CURRENT_TIMESTAMP,
            elapsed REAL, tool TEXT, status TEXT, source TEXT, ranking TEXT, guard TEXT, tokens TEXT)""")
        return db
    except Exception:
        db.close()
        raise


def record(elapsed,trace,ranking,tokens):
    # No prompts, customer identifiers, results or exception details enter the database.
    try:
        with closing(store()) as db, db:
            db.execute("""INSERT INTO activity(elapsed,tool,status,source,ranking,guard,tokens)
                          VALUES(?,?,?,?,?,?,?)""",
                       (elapsed,trace.get("tool"),trace.get("status","error"),trace.get("source"),
                        ranking,trace.get("guardrail"),json.dumps(tokens)))
            db.execute("DELETE FROM activity WHERE id<=last_insert_rowid()-?",(LIMIT,))
    except (sqlite3.Error,OSError):
        logging.getLogger(__name__).warning("Assistant metrics storage unavailable")


def live_activity():
    try:
        with closing(store()) as db:
            rows = [(*row[:-1],json.loads(row[-1])) for row in db.execute(
                "SELECT elapsed,tool,status,source,ranking,guard,tokens FROM activity ORDER BY id DESC LIMIT ?",(LIMIT,))]
    except (sqlite3.Error,OSError,ValueError):
        return {"unavailable":True}

    times = [r[0] for r in rows]
    q = quantiles(times,n=100,method="inclusive") if len(times)>1 else times*99
    counts = sum_counters(rows)
    return dict(requests=len(rows),reported=sum("prompt" in r[6] for r in rows),
                groq={k[5:]:v for k,v in counts.items() if k.startswith("groq:")},
                tokens={k:v for k,v in counts.items() if not k.startswith("groq:")},
                latency=[round(q[i],2) for i in (49,94,98)] if q else [],
                **{k:dict(Counter(r[i] for r in rows if r[i])) for i,k in enumerate(
                    ("tools","statuses","sources","rankings","guards"),1)})


def business(query,orders,lines,customers,months):
    # Both sources supply one row per checkout. Gross includes cancellations.
    def one(sql):
        return query(sql)[0]
    summary = one(f"""SELECT count(*) AS checkouts,count(cancelled_at) AS cancelled,
        coalesce(sum(amount),0) AS gross,
        coalesce(sum(amount) FILTER(WHERE cancelled_at IS NULL),0) AS net,
        count(DISTINCT buyer) FILTER(WHERE cancelled_at IS NULL) AS buyers,
        (SELECT count(*) FROM (SELECT buyer FROM ({orders}) h WHERE cancelled_at IS NULL
           GROUP BY buyer HAVING count(*)>1) r) AS repeat_buyers,
        (SELECT count(*) FROM {customers}) AS accounts,
        (SELECT count(*) FROM products) AS products
        FROM ({orders}) o""")
    trend = query(f"""SELECT CAST(date_trunc('month',stamp) AS DATE) AS month,
        count(*) AS checkouts,count(cancelled_at) AS cancelled,
        coalesce(sum(amount) FILTER(WHERE cancelled_at IS NULL),0) AS net
        FROM ({orders}) o GROUP BY 1 ORDER BY 1""")
    summary["months"] = months
    return dict(summary=summary,trend=trend,
        categories=query(f"""SELECT category,sum(amount) AS revenue,sum(quantity) AS units
            FROM ({lines}) l GROUP BY category ORDER BY revenue DESC,category LIMIT 8"""),
        products=query(f"""SELECT asin,max(title) AS title,sum(amount) AS revenue,
            sum(quantity) AS units,count(distinct order_id) AS orders
            FROM ({lines}) l GROUP BY asin ORDER BY revenue DESC,asin LIMIT 10"""),
        units=one(f"SELECT coalesce(sum(quantity),0) AS units FROM ({lines}) l")["units"])


def real(cur,months):
    def query(sql):
        cur.execute(sql)
        return cur.fetchall()
    # Only validated integer windows are accepted by the route.
    orders = """SELECT order_id,user_id buyer,total amount,cancelled_at,
        created_at AT TIME ZONE 'Asia/Kolkata' stamp FROM orders"""
    if months:
        orders += f""" WHERE created_at >= (date_trunc('month', now() AT TIME ZONE 'Asia/Kolkata')
                    - interval '{int(months)-1} months') AT TIME ZONE 'Asia/Kolkata'"""
    lines = f"""SELECT i.order_id,i.asin,i.name title,c.name category,i.quantity,
        i.price_inr*i.quantity amount FROM ({orders}) o JOIN order_items i USING(order_id)
        JOIN products p ON p.asin=i.asin JOIN categories c ON p.category_id=c.id WHERE o.cancelled_at IS NULL"""
    result = business(query,orders,lines,"users",months)
    result["cart"] = query("""SELECT count(distinct user_id) AS shoppers,
        coalesce(sum(quantity),0) AS units,coalesce(sum(price_inr*quantity),0) AS value
        FROM cart JOIN products USING(asin)""")[0]
    result["activity"] = live_activity()
    return result


def build():
    from pipelines.synthetic import connect
    output = {}
    with connect(DATA/"datasets/journeys") as db:
        def query(sql):
            result = db.execute(sql)
            fields = [c[0] for c in result.description]
            return [dict(zip(fields,row)) for row in result.fetchall()]
        db.execute("CREATE TEMP TABLE visits AS SELECT * FROM shopping_sessions")
        for months in (0,12,6,3):
            since = f"DATE '2026-12-01' - INTERVAL '{months} months'" if months else "DATE '2024-12-01'"
            orders = f"""SELECT order_id,customer_id buyer,total_paise/100.0 amount,cancelled_at,
                         ordered_at stamp FROM orders WHERE ordered_at>={since}"""
            lines = f"""SELECT order_id,asin,asin title,category,quantity,unit_paise*quantity/100.0 amount
                         FROM purchases JOIN products USING(asin) WHERE ordered_at>={since}"""
            entry = business(query,orders,lines,"customers",months)
            entry["funnel"] = query(f"""SELECT count(*) visits,countif(views>0) viewed,
                countif(additions>0) added,countif(order_id IS NOT NULL) checkout,countif(outcome='purchased') purchased,
                countif(outcome='abandoned') abandoned,countif(outcome='emptied') emptied,
                sum(searches+views+additions+removals) events,sum(searches) searches
                FROM visits WHERE started_at>={since}""")[0]
            entry["segments"] = query(f"""SELECT segment,count(distinct buyer) buyers,sum(amount) revenue
                FROM ({orders}) o JOIN customers ON buyer=customer_id WHERE cancelled_at IS NULL
                GROUP BY segment ORDER BY revenue DESC""")
            output[months] = entry
            print(months,entry["summary"],flush=True)
    import csv
    with (DATA/"catalog/products.csv").open(encoding="utf8") as f:
        names = {p[0]:p[2] for p in csv.reader(f)}
    for entry in output.values():
        for item in entry["products"]:
            item["title"] = names.get(item["asin"],item["asin"])
    target = DATA/"reports/analytics.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(output,default=str))
    temp.replace(target)


if __name__=="__main__":
    build()

