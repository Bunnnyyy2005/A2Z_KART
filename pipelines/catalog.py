"""Prepare a historical INR catalog. Use --import-db once, then --enrich to refresh.

Source: https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset
Save the Amazon-Products.csv download as data/catalog/products.zip.
"""
import argparse
import csv
import io
import itertools
import json
import os
import re
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/catalog"
TARGET = 120_000
DEPARTMENTS = {
    "Fashion": ["men's clothing", "women's clothing", "men's shoes", "women's shoes",
                "accessories", "bags & luggage"],
    "Electronics": ["tv, audio & cameras", "music"],
    "Kids & Baby": ["kids' fashion", "toys & baby products"],
    "Home & Kitchen": ["home & kitchen", "appliances"],
    "Automotive": ["car & motorbike"],
    "Sports & Fitness": ["sports & fitness"],
    "Beauty & Health": ["beauty & health"],
    "Groceries": ["grocery & gourmet foods"],
    "Pet Supplies": ["pet supplies"],
    "Industrial": ["industrial supplies"],
}
PARENT = {group: dept for dept, groups in DEPARTMENTS.items() for group in groups}
GARMENTS = {
    "Leggings": r"leggings?|jeggings?", "Trousers": r"pants?|trousers?|chinos?",
    "Dresses": r"dress(?:es)?", "Sarees": r"sarees?|saris?", "Kurtas": r"kurt[ai]s?",
    "Shorts": r"shorts", "Skirts": r"skirts?", "Jeans": r"jeans",
}
COLORS = re.compile(r"\b(carmine|crimson|maroon|burgundy|red|navy blue|blue|black|white|grey|gray|green|pink|yellow|purple|orange|brown|beige)\b", re.I)


def category(group, leaf, title):
    dept = PARENT[group]
    if leaf == "All Electronics":
        text = title.lower()
        accessory = re.search(
            r"\b(cases?|covers?|bags?|sleeves?|protectors?|stands?|chargers?|adapters?|cables?|"
            r"backpacks?|rucksacks?|portable laptop|speakers?|kit|tv|television|earphones?|"
            r"headphones?|earbuds?|buds|watch|mouse ?pad|tab|tablets?|tempered|glass|holder|hub|wrist rest)\b", text)
        if not accessory:
            memory = re.search(r"\d+\s*gb\b", text)
            if (re.search(r"\b(laptops?|macbook|chromebook)\b", text)
                    and re.search(r"\b(ryzen|intel|core|celeron|macbook|athlon|pentium)\b", text)
                    and not re.search(r"screen guard|compatible with|power bank|mouse", text)):
                leaf = "Laptops"
            elif memory and re.search(r"\b(smartphone|iphone|mobile phone|redmi|oneplus|realme|samsung galaxy|poco|vivo|oppo|iqoo)\b", text):
                leaf = "Smartphones"
            elif re.search(r"\bkeyboard\b", text) and not re.search(r"piano|yamaha|musical|casio|midi", text):
                leaf = "Keyboards"
            elif re.search(r"\bmouse\b", text):
                leaf = "Mice"
        group = "Devices & Accessories"
    if leaf in ("Innerwear", "Lingerie & Nightwear", "Shirts", "T-shirts & Polos"):
        pass  # Keep specific source labels, e.g. "dress shirt" and "boxer pants".
    elif leaf == "Ethnic Wear" and re.search(r"\bkurt[ai]s?\b", title, re.I):
        leaf = "Kurtas"
    elif group.endswith("clothing") or leaf == "Kids' Clothing":
        for name, pattern in GARMENTS.items():
            if re.search(rf"\b({pattern})\b", title, re.I):
                leaf = name
                break
    middle = group.title().replace("'S", "'s").replace("Tv,", "TV,")
    return (dept, leaf) if middle == dept else (dept, middle, leaf)


def number(value):
    try:
        n = Decimal(value.replace("₹", "").replace(",", ""))
        if n.is_finite() and 0 < n < 1_000_000_000:
            return n
    except InvalidOperation:
        pass
    return None


def prepare():
    buckets, ids, names = {}, set(), set()
    with zipfile.ZipFile(DATA / "products.zip") as archive:
        source = io.TextIOWrapper(archive.open("Amazon-Products.csv"), encoding="utf8")
        for row in csv.DictReader(source):
            group, leaf = row["main_category"], row["sub_category"]
            title = " ".join(row["name"].split())
            asin = re.search(r"/dp/([A-Z0-9]{10})(?:[/?]|$)", row["link"])
            if group not in PARENT or not title or not asin or asin[1] in ids or title.casefold() in names:
                continue
            image = row["image"]
            if not re.fullmatch(r"https://m.media-amazon.com/images/I/[\w.+%-]+\.(jpg|png|jpeg)", image):
                continue
            path = category(group, leaf, title)
            bucket = buckets.setdefault(path, [])
            if len(bucket) >= 3000:
                continue
            mrp = number(row["actual_price"])
            price = number(row["discount_price"]) or mrp
            if not price or price < 1 or (mrp and price > mrp):
                continue
            rating = number(row["ratings"])
            count = number(row["no_of_ratings"])
            meta = {"source_category": leaf, "source_group": group}
            if rating and rating <= 5:
                meta["rating"] = float(rating)
            if count and count == int(count):
                meta["rating_count"] = int(count)
            colors = sorted(set(COLORS.findall(title.lower())))
            if colors:
                meta["color_terms"] = colors
            ids.add(asin[1])
            names.add(title.casefold())
            bucket.append((asin[1], title, price, mrp, image, json.dumps(meta)))

    # Round-robin sampling prevents large source categories dominating the catalog.
    paths = {}
    with (DATA / "products.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        n = 0
        for batch in itertools.zip_longest(*buckets.values()):
            for path, item in zip(buckets, batch):
                if item is None or n >= TARGET:
                    continue
                for depth in range(1, len(path) + 1):
                    paths.setdefault(path[:depth], len(paths) + 1)
                writer.writerow((item[0], paths[path], *item[1:]))
                n += 1
            if n == TARGET:
                break
    if n != TARGET:
        raise ValueError(f"Only {n} qualifying records, import stopped")
    with (DATA / "categories.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        for path, key in paths.items():
            writer.writerow((key, paths.get(path[:-1]), path[-1]))
    print(n, "products,", len(paths), "category nodes", flush=True)


def import_db():
    load_dotenv(ROOT / ".env")
    with psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=15) as db:
        with db.cursor() as cur:
            # Refuse to replace an existing catalog. DDL and COPY commit together.
            cur.execute("""
                CREATE SCHEMA kart_v2;
                CREATE TABLE kart_v2.categories (
                    id integer PRIMARY KEY, parent_id integer REFERENCES kart_v2.categories,
                    name text NOT NULL, UNIQUE(parent_id, name)
                );
                CREATE TABLE kart_v2.products (
                    asin varchar(10) PRIMARY KEY,
                    category_id integer NOT NULL REFERENCES kart_v2.categories,
                    name text NOT NULL, price_inr numeric(12,2) NOT NULL CHECK(price_inr > 0),
                    mrp_inr numeric(12,2) CHECK(mrp_inr >= price_inr),
                    image_url text NOT NULL, metadata jsonb NOT NULL
                );
            """)
            for table in ("categories", "products"):
                with (DATA / f"{table}.csv").open("rb") as source:
                    cur.copy_expert(f"COPY kart_v2.{table} FROM STDIN WITH (FORMAT CSV, ENCODING 'UTF8')",
                                    source, size=262144)
            cur.execute("""
                CREATE INDEX ON kart_v2.products(category_id, price_inr);
                CREATE INDEX ON kart_v2.products USING gin(to_tsvector('simple', name));
                ANALYZE kart_v2.products;
                SELECT count(*), count(distinct name), pg_size_pretty(pg_total_relation_size('kart_v2.products'))
                FROM kart_v2.products;
            """)
            result = cur.fetchone()
            if result[:2] != (TARGET, TARGET):
                raise ValueError("Unexpected catalog size or duplicate names")
    print("Committed:", result)


BRANDS = """Dell|HP|Lenovo|Apple|Acer|ASUS|Honor|Samsung|OnePlus|Redmi|realme|OPPO|vivo|POCO|iQOO|Nokia|Motorola|Xiaomi|LG|Sony|Canon|Nikon|Logitech|Portronics|boAt|JBL|Philips|Bose|Noise|Zebronics|SanDisk|Crucial|Amazon Basics|AmazonBasics|Puma|Adidas|Nike|Bata|Sparx|Campus|Allen Solly|Van Heusen|Levi's|Jockey|GoSriKi|ANNI DESIGNER|Spykar|Pepe Jeans|Titan|Fastrack|Casio|Clovia|Hopscotch|Havells|Bajaj|Prestige|Milton|Nivia|Lakme|Nivea|Dove|Himalaya""".split("|")
BRAND = re.compile(r"^(?:\(Renewed\)\s*)?(" + "|".join(map(re.escape, BRANDS)) + r")\b", re.I)
MATERIAL = re.compile(r"\b(cotton|linen|silk|polyester|denim|rayon|wool|nylon|viscose|chiffon|georgette|satin|leather|spandex|elastane)\b", re.I)
SPECS = {
    "ram_gb": r"(?<![\d.])(\d{1,2})\s*gb\s+(?:s?dram|ram)\b",
    "storage_gb": r"(?<![\d.])(\d{2,4})\s*gb\s*(?:storage|ssd|rom|hdd)\b",
    "battery_mah": r"\b(\d{4,5})\s*mah\b",
    "refresh_hz": r"\b(60|90|120|144|165|240)\s*hz\b",
}


def attributes(title, leaf, group):
    """Only title evidence. Missing attributes are unknown, not invented defaults."""
    values = {}
    brand = BRAND.match(title)
    if brand:
        values["brand"] = next(b for b in BRANDS if b.lower() == brand[1].lower())
    if PARENT[group] in ("Fashion", "Kids & Baby"):
        materials = sorted(set(MATERIAL.findall(title.lower())))
        if materials:
            values["material_terms"] = materials
        fit = re.search(r"\b(slim|regular|relaxed|straight|skinny|loose)[ -]fit\b", title, re.I)
        if fit:
            values["fit"] = fit[1].lower()
        size = re.search(r"\bsize\s*[:=-]?\s*(XXXL|XXL|XL|XS|S|M|L|\d{2})\b", title, re.I)
        if size:
            values["size_term"] = size[1].upper()
    if leaf in ("Smartphones", "Laptops"):
        # Do not interpret virtual/expandable memory as installed RAM.
        base = re.split(r"\b(?:up\s*to|expandable|virtual|extended)\b", title, flags=re.I)[0]
        for key, pattern in SPECS.items():
            match = re.search(pattern, base if key == "ram_gb" else title, re.I)
            if match:
                values[key] = int(match[1])
        cpu = re.search(r"\b(?:snapdragon \d+(?: gen \d+)?|dimensity \d+|ryzen [3579] \w+|core i[3579](?:-\w+)?)\b", title, re.I)
        if cpu:
            values["processor_term"] = cpu[0]
    return values


def stage():
    """Validate local input and stage only derived fields for the existing catalog."""
    with (DATA / "categories.csv").open(encoding="utf8") as f:
        nodes = {int(i): (int(parent or 0), name) for i, parent, name in csv.reader(f)}
    paths = {}
    for key in nodes:
        path, seen, i = (), set(), key
        while i:
            if i in seen:
                raise ValueError("Category cycle")
            seen.add(i)
            i, name = nodes[i]
            path = (name,) + path
        if path in paths:
            raise ValueError("Duplicate category path")
        paths[path] = key
    buf = io.StringIO()
    writer = csv.writer(buf)
    with (DATA / "products.csv").open(encoding="utf8") as f:
        for asin, _, title, _, _, _, raw in csv.reader(f):
            meta = json.loads(raw)
            group = meta["source_group"]
            path = category(group, meta["source_category"], title)
            attr = attributes(title, path[-1], group)
            writer.writerow((asin, title, paths[path], json.dumps(attr)))
    buf.seek(0)
    return nodes, buf


RELATIONS = r"""
CREATE MATERIALIZED VIEW IF NOT EXISTS kart_v2.product_relationships AS
WITH choices AS (
    SELECT p.asin, p.category_id, p.price_inr, p.name, c.name AS leaf, parent.name AS audience,
           (p.metadata->>'rating')::numeric AS rating,
           (p.metadata->>'rating_count')::bigint AS reviews
    FROM kart_v2.products p JOIN kart_v2.categories c ON c.id=p.category_id
    JOIN kart_v2.categories parent ON parent.id=c.parent_id
    WHERE c.name IN ('Laptops','Smartphones','Mice','Headphones','Keyboards','Shirts',
                     'Trousers','Jeans','Formal Shoes','Kurtas','Leggings','Watches')
), neighbors AS (
    SELECT asin, price_inr,
           lag(asin) OVER w AS cheaper, lag(price_inr) OVER w AS low,
           lead(asin) OVER w AS dearer, lead(price_inr) OVER w AS high
    FROM choices
    WINDOW w AS (PARTITION BY category_id ORDER BY price_inr, asin)
), best AS (
    SELECT *, row_number() OVER (PARTITION BY category_id
        ORDER BY (rating*reviews+4*100)/(reviews+100) DESC, reviews DESC, price_inr, asin) AS position
    FROM choices WHERE reviews >= 10 AND rating >= 4
      AND (leaf <> 'Formal Shoes' OR name !~* 'insoles?|inserts?|shoe care')
      AND (leaf <> 'Headphones' OR (price_inr <= 3000
           AND name ~* '\m(wired|wireless|bluetooth|earphones?|earbuds?)\M'
           AND name !~* '\m(stands?|holders?|hangers?|cables?|cushions?)\M'))
      AND (leaf <> 'Keyboards' OR price_inr <= 3500)
      AND (leaf NOT IN ('Headphones','Mice','Keyboards')
           OR name !~* '\m(kids|girls|boys|wrist rest|earpads?|replacement|cover|case|adapter)\M')
      AND (leaf <> 'Watches' OR name ~* '\m(men|mens|unisex)\M')
), rules(source, target) AS (
    VALUES ('Laptops','Mice'), ('Laptops','Headphones'), ('Laptops','Keyboards'),
           ('Smartphones','Headphones'), ('Shirts','Trousers'), ('Shirts','Formal Shoes'),
           ('Shirts','Watches'), ('Kurtas','Leggings')
)
SELECT n.asin, v.other AS related_asin, 'alternative'::text AS kind,
       'same_category_price_within_20pct'::text AS reason
FROM neighbors n CROSS JOIN LATERAL (VALUES (cheaper,low),(dearer,high)) v(other,amount)
WHERE v.amount BETWEEN n.price_inr * 0.8 AND n.price_inr * 1.2
UNION ALL
SELECT a.asin, b.asin, 'complement', 'category_pair_top_rated'
FROM choices a JOIN rules r ON r.source=a.leaf
JOIN best b ON b.leaf=r.target AND b.position <= 3
WHERE (b.leaf NOT IN ('Trousers','Leggings') OR a.audience=b.audience)
  AND b.price_inr <= a.price_inr * 3
WITH NO DATA;
CREATE UNIQUE INDEX IF NOT EXISTS relationship_key
ON kart_v2.product_relationships(asin,kind,related_asin);
REFRESH MATERIALIZED VIEW kart_v2.product_relationships;
"""


def enrich():
    nodes, data = stage()
    load_dotenv(ROOT / ".env")
    with psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=15) as db, db.cursor() as cur:
        cur.execute("SELECT id, coalesce(parent_id,0), name FROM kart_v2.categories")
        if nodes != {i: (p, n) for i, p, n in cur.fetchall()}:
            raise ValueError("Local and Neon hierarchies differ")
        cur.execute("""
            CREATE TEMP TABLE derived(asin text PRIMARY KEY, title text, leaf int, attrs jsonb)
            ON COMMIT DROP
        """)
        cur.copy_expert("COPY derived FROM STDIN WITH CSV", data, size=262144)
        cur.execute("""
            ANALYZE derived;
            SELECT count(*), count(*) FILTER (WHERE p.category_id <> d.leaf)
            FROM kart_v2.products p JOIN derived d USING (asin)
            WHERE p.name=d.title AND p.price_inr>0 AND p.image_url LIKE 'https://m.media-amazon.com/images/I/%%'
              AND p.metadata ?& ARRAY['source_group','source_category']
        """)
        total, moved = cur.fetchone()
        if total != TARGET:
            raise ValueError(f"Catalog audit failed: {total} matched")
        cur.execute("""
            UPDATE kart_v2.products p SET category_id=d.leaf,
                metadata=CASE WHEN d.attrs='{}' THEN p.metadata-'title_attributes'
                              ELSE p.metadata || jsonb_build_object('title_attributes',d.attrs) END
            FROM derived d WHERE p.asin=d.asin AND
                (p.category_id<>d.leaf OR coalesce(p.metadata->'title_attributes','{}')<>d.attrs);
        """)
        print("Audited, recategorized, updated:", total, moved, cur.rowcount, flush=True)
        cur.execute(RELATIONS)
        cur.execute("""
            SELECT kind,count(*),count(distinct asin),bool_or(asin=related_asin)
            FROM kart_v2.product_relationships GROUP BY kind
        """)
        results = cur.fetchall()
        if len(results) != 2 or any(row[3] for row in results):
            raise ValueError("Invalid relationship snapshot")
    print("Committed (kind, links, sources, self-links):", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-db", action="store_true")
    parser.add_argument("--enrich", action="store_true")
    args = parser.parse_args()
    if not args.enrich or args.import_db:
        prepare()
    if args.import_db:
        import_db()
    if args.enrich:
        enrich()
