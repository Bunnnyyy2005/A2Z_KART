"""Run python -m pipelines.synthetic to build the local A2Z Kart simulation, or --check to audit it.

All timestamps are India local time. Monetary columns are integer paise.
Join events to products by ASIN and to orders by session_id. An order is a
checkout, including subsequent cancellations. For ML, use only past events,
never future session outcomes. Customer segment and affinity are simulator
parameters, not observed features. The same catalog/seed reproduces the run.
"""
import argparse
import csv
import json
from contextlib import ExitStack

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.catalog import DATA as CATALOG, category, attributes

DATA = CATALOG.parent / "datasets"

OUT = DATA / "synthetic"
SEED = 42005
USERS, ORDERS, SESSIONS = 100_000, 1_000_000, 4_000_000
START = np.datetime64("2024-12-01", "s")
END = np.datetime64("2026-12-01", "s")
TRAIN_END, VALID_END = "2026-08-01", "2026-10-01"
SEGMENTS = ["budget", "regular", "premium", "occasional", "bulk", "frequent_returns"]


def catalog(behavior=False):
    # Reuse the same classification rules as the enriched catalog in Neon.
    with (CATALOG / "categories.csv").open(encoding="utf8") as f:
        nodes = {int(i): (int(parent or 0), name) for i, parent, name in csv.reader(f)}
    paths = {}
    for key in nodes:
        path, i = (), key
        while i:
            i, name = nodes[i]
            path = (name,) + path
        paths[path] = key
    records = []
    with (CATALOG / "products.csv").open(encoding="utf8") as f:
        for asin, _, title, price, _, _, raw in csv.reader(f):
            meta = json.loads(raw)
            path = category(meta["source_group"], meta["source_category"], title)
            record = (asin, paths[path], path[0], path[-1], int(round(float(price)*100)))
            if behavior:
                brand = attributes(title,path[-1],meta["source_group"]).get("brand")
                record += (brand, (meta.get("color_terms") or [None])[0],meta.get("rating"))
            records.append(record)
    fields = ["asin","category_id","department","category","price_paise"]
    return pa.table(dict(zip(fields+["brand","color","rating"], zip(*records))))


def population(rng, departments):
    seg = rng.choice(6, USERS, p=[.30,.25,.10,.20,.10,.05])
    favorite = rng.choice(departments, USERS)
    joined = rng.integers(-365, 640, USERS)
    starts = np.maximum(joined, 0)
    days = int((END-START)/np.timedelta64(1, "D"))
    # Some customers stop visiting well before the end of the observation period.
    stops = np.where(rng.random(USERS)<.22, rng.integers(starts+30, days), days)
    activity = rng.lognormal(0, .85, USERS)*np.take([1,1.4,1.2,.25,1.6,1],seg)
    activity *= stops-starts
    customers = pa.table({
        "customer_id":np.arange(1,USERS+1,dtype="i4"), "joined_on":(START+joined.astype("timedelta64[D]")).astype("datetime64[D]"),
        "segment":np.take(SEGMENTS,seg), "favorite_department":favorite,
    })
    who = rng.choice(USERS, SESSIONS, p=activity/activity.sum()).astype("i4")
    calendar = START + np.arange(days).astype("timedelta64[D]")
    months = calendar.astype("datetime64[M]").astype(int)%12+1
    weekend = (np.arange(days)+6)%7 >= 5  # Dec 1, 2024 was Sunday.
    demand = (1+.28*weekend)*(1+.45*np.isin(months,[10,11])+.18*(months==12))
    cdf = np.r_[0,demand.cumsum()]
    day = np.searchsorted(cdf, rng.uniform(cdf[starts[who]],cdf[stops[who]]),side="right")-1
    w = np.array([3,2,1,1,1,2,4,6,8,9,9,10,12,12,9,8,10,12,15,18,22,21,16,7])
    hour = rng.choice(24, SESSIONS, p=w/w.sum())
    seconds = day*86400+hour*3600+rng.integers(0,2500,SESSIONS)
    # Weighted sampling without replacement fixes checkout count without fixing per-user totals.
    propensity = np.take([.8,1.2,1.3,.55,1.55,1.1],seg[who])*(1+.25*(demand[day]>1.4))
    paid = np.zeros(SESSIONS,dtype=bool)
    paid[np.argpartition(rng.exponential(size=SESSIONS)/propensity,ORDERS-1)[:ORDERS]]=True
    ix = np.argsort(seconds,kind="stable")
    return customers, seg, who[ix], seconds[ix], paid[ix]


def shopping_model(rng, products, leaves, segment, favorite, dept):
    """Persistent households and category-specific shopping missions. Private state stays in memory."""
    # Leaf IDs in data/catalog/categories.csv. Rows represent aisles, not prescribed product bundles.
    aisles = np.array([
        [19,62,134,19,134,62], [87,79,39,87,79,120], [22,21,22,21,22,21],
        [65,26,124,29,65,26], [39,79,120,119,39,79], [101,91,101,91,101,91],
        [132,97,51,141,95,149], [56,60,77,70,54,69], [57,61,53,37,152,77],
        [14,13,12,78,32,135], [10,78,135,11,151,12], [43,42,32,135,42,142],
        [114,116,86,115,114,82], [40,84,82,88,74,86], [153,71,136,128,137,33],
        [45,46,47,48,121,45], [103,112,129,144,109,104],
    ])
    category_ids = products["category_id"].to_numpy()
    lookup = {c:dept[i] for i,c in enumerate(category_ids)}
    matching = np.array([[i for i,row in enumerate(aisles) if lookup[row[0]]==d] or [0]
                         for d in range(dept.max()+1)],dtype=object)
    main = np.array([rng.choice(matching[d]) for d in favorite])
    routine = rng.choice(6,USERS,p=[.44,.25,.09,.07,.12,.03])
    regularity = rng.beta(4,2,USERS)
    cycle = rng.integers(12,45,USERS)
    taste = rng.normal(0,.42,USERS)
    price = np.log(products["price_paise"].to_numpy())
    typical = np.array([np.median(price[category_ids==c]) if c in lookup else 0 for c in range(len(leaves))])
    brand,color = [np.unique(products[k].to_pandas().fillna("").to_numpy(),return_inverse=True)[1]
                   for k in ("brand","color")]
    tier = np.take([0,1,2,1,0,1],segment)
    # Each household considers alternatives before settling on a preferred assortment.
    def assortment(missions):
        c = aisles[missions]
        pool = leaves[c[:,:,None],tier[:,None,None],rng.integers(4096,size=(*c.shape,5))]
        score = rng.gumbel(size=pool.shape)-abs(price[pool]-typical[c,None]-taste[:,None,None])
        for attr in (brand,color):
            liked = attr[pool[:,0,0],None,None]
            score += 1.5*((liked!=0)&(attr[pool]==liked))
        return np.take_along_axis(pool,score.argmax(axis=2)[:,:,None],axis=2)[:,:,0]
    staples, interests = assortment(routine), assortment(main)
    # Shared seasonal displays create associations without assigning orders to fixed kits.
    displays = leaves[aisles[:,None,None,:],np.arange(3)[None,:,None,None],
                      rng.integers(4096,size=(len(aisles),3,128,6))]
    def session(u,day):
        due = (day+u)%cycle[u] < 7
        routine_visit = rng.random(len(u)) < .26+.25*regularity[u]+.2*due
        explore = rng.random(len(u)) < .32
        mission = np.where(routine_visit,routine[u],np.where(explore,rng.integers(len(aisles),size=len(u)),main[u]))
        recurring = mission<6
        shelf = displays[mission,tier[u],(rng.integers(24,size=len(u))+day//60*9)%128]
        personal = np.where(routine_visit[:,None],staples[u],interests[u])
        chance = np.where(routine_visit,.42+.46*regularity[u]+.08*due,
                          np.where(explore,0,np.where(recurring,.58,.12)))
        slots = np.argsort(rng.random(shelf.shape),axis=1)
        row = np.arange(len(u))
        def pick(j):
            slot = slots[:,j]
            c = aisles[mission,slot]
            fresh = leaves[c,tier[u],rng.integers(4096,size=len(u))]
            display = rng.random(len(u))<(.36+.13*(tier[u]==0))
            pick = np.where(display,shelf[row,slot],fresh)
            # Do not turn laptops or phones into routine replenishment items.
            loyal = (rng.random(len(u))<chance)&~np.isin(c,[10,14,43,74,142])
            return np.where(loyal,personal[row,slot],pick)
        return pick
    return session


def build(folder,behavior=False,journeys=False):
    rng = np.random.default_rng(SEED+int(behavior)+74*int(journeys))
    products = pq.read_table(DATA/"behavior"/"products.parquet") if journeys else catalog(behavior)
    pq.write_table(products, folder/"products.parquet")
    asin = products["asin"].to_numpy()
    price = products["price_paise"].to_numpy()
    cat = products["category_id"].to_numpy()
    depts, dept = np.unique(products["department"].to_numpy(),return_inverse=True)
    customers, segment, users, clock, converted = population(rng,depts)
    pq.write_table(customers, folder/"customers.parquet")
    favorite = np.searchsorted(depts,customers["favorite_department"].to_numpy())

    # Each row in a pool is a popularity-weighted price tier within a department/category.
    popularity = rng.lognormal(0,1.2,len(asin))
    def pools(groups):
        result = np.zeros((groups.max()+1,3,4096),dtype="i4")
        for g in np.unique(groups):
            ids = np.flatnonzero(groups==g)
            median = np.median(price[ids])
            for tier,center in enumerate([.45,1,2.5]):
                weights = popularity[ids]*np.exp(-.5*(np.log(price[ids]/median/center)/1.15)**2)
                result[g,tier] = rng.choice(ids,4096,p=weights/weights.sum())
        return result
    departments, leaves = pools(dept), pools(cat)
    if behavior:
        shopping = shopping_model(rng,products,leaves,segment,favorite,dept)
    if journeys:
        # Stable household preferences, kept private from ranking features.
        brand = np.unique(products["brand"].to_pandas().fillna("").to_numpy(),return_inverse=True)[1]
        style = np.unique(products["color"].to_pandas().fillna("").to_numpy(),return_inverse=True)[1]
        budget = rng.normal(0,.45,USERS)
        research = rng.beta(2,2,USERS)
        preferred = departments[favorite,np.take([0,1,2,1,0,1],segment),rng.integers(4096,size=USERS)]
        log_price = np.log(price)
        median = np.zeros(len(leaves))
        for c in np.unique(cat):
            median[c] = np.median(log_price[cat==c])
    names = {}
    for i,name in zip(cat,products["category"].to_numpy()):
        names.setdefault(name,set()).add(i)
    pairs = {"Laptops":["Mice","Headphones","Keyboards"], "Smartphones":["Headphones"],
             "Shirts":["Trousers","Formal Shoes","Watches"], "Kurtas":["Leggings"],
             "Jeans":["T-shirts & Polos","Casual Shoes"], "Cameras":["Camera Accessories"]}
    related = np.zeros((cat.max()+1,6),dtype=int)
    with (CATALOG / "categories.csv").open(encoding="utf8") as f:
        nodes = {int(i):(parent,name) for i,parent,name in csv.reader(f)}
    parents = {i:parent for i,(parent,_) in nodes.items()}
    for source, targets in pairs.items():
        for i in names[source]:
            if nodes[int(parents[i])][1] == "Kids' Fashion":
                continue
            links = [min(names[t],key=lambda k:(parents[k]!=parents[i],k)) for t in targets]
            related[i] = np.resize(links,6)

    with ExitStack() as stack:
        writers = {}
        def write(name, **fields):
            table = pa.table(fields)
            if name not in writers:
                writers[name] = stack.enter_context(pq.ParquetWriter(folder/(name+".parquet"),table.schema,compression="zstd"))
            writers[name].write_table(table)

        order_no = 0
        for begin in range(0,SESSIONS,100_000):
            sl = slice(begin,begin+100_000)
            u, paid = users[sl], converted[sl]
            n = len(u)
            sid = np.arange(begin+1,begin+n+1,dtype="i4")
            start = START + clock[sl].astype("timedelta64[s]")
            seg = segment[u]
            tier = np.take([0,1,2,1,0,1],seg)
            dep = np.where(rng.random(n)<.65,favorite[u],rng.integers(len(depts),size=n))
            first = departments[dep,tier,rng.integers(4096,size=n)]
            if behavior:
                pick = shopping(u,clock[sl]//86400)
                general = rng.random(n)<.1
                first = np.where(general,first,pick(0))
                dep = dept[first]
            # Browse sessions may end at a view, cart addition or removal.
            intent = paid | (rng.random(n)<.24)
            count = np.where(paid,rng.choice([1,2,3,4,5],n,p=[.27,.27,.23,.15,.08]),1)
            views = rng.integers(0,4,n)
            events = []
            elapsed = np.zeros(n,dtype="i4")
            def event(kind,mask,item,qty=0):
                idx = np.flatnonzero(mask)
                elapsed[idx] += rng.integers(3,39 if journeys else 61,len(idx))
                events.append((idx,elapsed[idx],np.full(len(idx),kind,dtype="U12"),item[idx],
                               np.broadcast_to(qty,n)[idx]))

            event("search",rng.random(n)<.48,first)
            for j in range(3):
                other = leaves[cat[first],tier,rng.integers(4096,size=n)]
                event("view", (views>j)&(other!=first), other)
            if journeys:
                # Browsing depth and planned categories do not depend on checkout or basket size.
                # Four potential needs, including research-only and abandoned visits.
                row = np.arange(n)
                needs = np.column_stack([pick(j) for j in range(1,5)])
                needs[general] = departments[dep[general,None],tier[general,None],
                                              rng.integers(4096,size=(general.sum(),4))]
                planned = rng.random(n)<(.25+.60*research[u])
                depth = np.where(planned,rng.integers(1,5,n),0)
                for j in range(4):
                    base = needs[:,j]
                    c = cat[base]
                    alternatives = leaves[c[:,None],tier[:,None],rng.integers(4096,size=(n,3))]
                    options = np.column_stack([base,alternatives])
                    utility = -abs(log_price[options]-median[c,None]-budget[u,None])
                    utility[:,0] += 1.4
                    for attr in (brand,style):
                        liked = attr[preferred[u],None]
                        utility += .9*((liked>0)&(attr[options]==liked))
                        utility += .5*((attr[first,None]>0)&(attr[options]==attr[first,None]))
                    # Browse a randomized shortlist, then decide with additional noise.
                    shortlist = np.argsort(-(utility+rng.gumbel(size=utility.shape)),axis=1)[:,:2]
                    viewed = options[row[:,None],shortlist]
                    event("search",(depth>j)&(rng.random(n)<.32),base)
                    event("view",depth>j,viewed[:,0])
                    both = (depth>j)&(rng.random(n)<research[u])&(viewed[:,0]!=viewed[:,1])
                    event("view",both,viewed[:,1])
                    score = utility+rng.gumbel(size=utility.shape)
                    score[row,shortlist[:,0]] += 1.2*(depth>j)
                    score[row,shortlist[:,1]] += 1.2*both
                    needs[:,j] = np.where(depth>j,options[row,score.argmax(1)],base)
                # Basket order need not match the order of research.
                needs = np.take_along_axis(needs,rng.random(needs.shape).argsort(1),axis=1)
            lines, chosen = [], []
            total = np.zeros(n,dtype="i8")
            for j in range(5):
                active = count>j
                product = first.copy()
                if j:
                    target = related[cat[first],rng.integers(6,size=n)]
                    product = departments[dep,tier,rng.integers(4096,size=n)]
                    match = (target>0)&(rng.random(n)<.78)
                    product[match] = leaves[target[match],tier[match],rng.integers(4096,size=match.sum())]
                    if journeys:
                        product = needs[:,j-1].copy()
                    elif behavior:
                        product = np.where(general,product,pick(j))
                    while (dup:=active & np.any(np.array(chosen)==product,axis=0)).any():
                        product[dup] = departments[dep[dup],tier[dup],rng.integers(4096,size=dup.sum())]
                chosen.append(product)
                qty = np.where(seg==4,rng.integers(2,9,n),rng.choice([1,2,3],n,p=[.89,.09,.02])).astype("i2")
                if behavior:
                    qty[(price[product]>500000)&(seg!=4)] = 1
                event("view",active,product)
                event("add",active&intent,product,qty)
                event("remove",active&intent&~paid&(rng.random(n)<.38),product,qty)
                bought = np.flatnonzero(active&paid)
                lines.append((bought,product[bought],qty[bought]))
                total[bought] += price[product[bought]]*qty[bought]

            ii,dt,kinds,items,units = [np.concatenate(col) for col in zip(*events)]
            order = np.lexsort((dt,ii))
            ix = ii[order]
            write("events",session_id=sid[ix],customer_id=u[ix]+1,
                  event_at=start[ix]+dt[order].astype("timedelta64[s]"),event=kinds[order],
                  category_id=cat[items[order]],asin=pa.array(asin[items[order]],mask=kinds[order]=="search"),
                  quantity=units[order].astype("i2"))
            oid = order_no+paid.cumsum(dtype="i4")
            order_no = int(oid[-1])
            at = start[paid]+(elapsed[paid]+rng.integers(5,60,paid.sum())).astype("timedelta64[s]")
            cancelled = rng.random(len(at))<np.where(seg[paid]==5,.28,.045)
            refund = at+rng.integers(1,121,len(at)).astype("timedelta64[s]")
            write("orders",order_id=oid[paid],customer_id=u[paid]+1,session_id=sid[paid],
                  ordered_at=at,total_paise=total[paid],cancelled_at=pa.array(refund,mask=~cancelled))
            idx,sku,units = [np.concatenate(col) for col in zip(*lines)]
            write("order_items",order_id=oid[idx],asin=asin[sku],quantity=units,unit_paise=price[sku])
            if order_no//200000 != (order_no-paid.sum())//200000:
                print(f"{order_no:,} checkouts",flush=True)


def connect(folder=OUT):
    """In-memory DuckDB views over the five local files. No Neon credentials needed."""
    db = duckdb.connect(config={"memory_limit":"1400MB","threads":3})
    for table in ("products","customers","orders","order_items","events"):
        db.read_parquet(str(folder/(table+".parquet"))).create_view(table)
    db.execute(f"""
        CREATE MACRO period(t) AS CASE
          WHEN t < TIMESTAMP '{TRAIN_END}' THEN 'train'
          WHEN t < TIMESTAMP '{VALID_END}' THEN 'validation' ELSE 'test' END;
        CREATE VIEW purchases AS SELECT order_id, session_id, customer_id, ordered_at,
            period(ordered_at) AS split, asin, quantity, unit_paise
            FROM orders JOIN order_items USING(order_id) WHERE cancelled_at IS NULL;
        CREATE VIEW shopping_sessions AS
            WITH visits AS (
                SELECT session_id, customer_id, min(event_at) AS started_at,
                    countif(event='search') AS searches, countif(event='view') AS views,
                    countif(event='add') AS additions, countif(event='remove') AS removals
                FROM events GROUP BY session_id,customer_id
            )
            SELECT visits.*, period(started_at) AS split, order_id,
                CASE WHEN cancelled_at IS NOT NULL THEN 'cancelled'
                     WHEN order_id IS NOT NULL THEN 'purchased'
                     WHEN additions>removals THEN 'abandoned'
                     WHEN additions>0 THEN 'emptied'
                     ELSE 'browsed' END AS outcome
            FROM visits LEFT JOIN orders USING(session_id,customer_id);
        CREATE VIEW monthly_sales AS SELECT date_trunc('month',ordered_at) AS month,
            count(*) AS checkouts, count(cancelled_at) AS cancellations,
            sum(CASE WHEN cancelled_at IS NULL THEN total_paise ELSE 0 END)/100 AS net_inr
            FROM orders GROUP BY 1 ORDER BY 1;
    """)
    return db


def audit(folder):
    with connect(folder) as db:
        def row(sql):
            return db.execute(sql).fetchone()

        def check(label,sql,expected=(0,)):
            result = row(sql)
            if result != expected:
                raise ValueError(f"{label}: {result}, expected {expected}")
            print("Passed:",label,flush=True)

        check("customers","SELECT count(*),count(distinct customer_id) FROM customers",(USERS,USERS))
        check("products","SELECT count(*),count(distinct asin) FROM products",(120000,120000))
        check("checkouts","SELECT count(*),count(distinct order_id),count(distinct session_id) FROM orders",
              (ORDERS,ORDERS,ORDERS))
        check("customer and cancellation dates","""
            SELECT count(*) FROM orders LEFT JOIN customers USING(customer_id)
            WHERE joined_on IS NULL OR joined_on>ordered_at OR total_paise<=0 OR
                  cancelled_at NOT BETWEEN ordered_at AND ordered_at+INTERVAL 2 MINUTE
        """)
        check("line prices and foreign keys","""
            SELECT count(*) FROM order_items i LEFT JOIN products USING(asin)
            LEFT JOIN orders USING(order_id)
            WHERE price_paise IS DISTINCT FROM unit_paise OR quantity<=0 OR session_id IS NULL
        """)
        check("distinct basket items and totals","""
            WITH sums AS (SELECT order_id,sum(quantity*unit_paise) AS amount,
                count(*) AS lines,count(distinct asin) AS skus FROM order_items GROUP BY order_id)
            SELECT count(*) FROM orders LEFT JOIN sums USING(order_id)
            WHERE amount IS DISTINCT FROM total_paise OR lines<>skus
        """)
        check("session ownership and chronology","""
            WITH visits AS (SELECT session_id,min(customer_id) AS customer_id,
                max(customer_id) AS last_user,min(event_at) AS first_at,max(event_at) AS last_at
                FROM events GROUP BY session_id)
            SELECT count(*),count(*) FILTER(WHERE c.joined_on IS NULL OR first_at<c.joined_on
                OR v.customer_id<>last_user OR o.customer_id<>v.customer_id OR last_at>=ordered_at)
            FROM visits v LEFT JOIN customers c USING(customer_id) LEFT JOIN orders o USING(session_id)
        """,(SESSIONS,0))
        check("checkout matches cart additions","""
            WITH adds AS (SELECT order_id,asin,quantity FROM events JOIN orders USING(session_id)
                          WHERE event='add')
            SELECT count(*) FROM adds FULL JOIN order_items USING(order_id,asin,quantity)
            WHERE adds.asin IS NULL OR order_items.asin IS NULL
        """)
        check("event product categories","""
            SELECT count(*) FROM events e LEFT JOIN products p USING(asin)
            WHERE (event='search' AND e.asin IS NOT NULL)
               OR (event<>'search' AND e.category_id IS DISTINCT FROM p.category_id)
        """)
        check("sessions do not cross split boundaries","""
            SELECT count(*) FROM (SELECT session_id FROM events GROUP BY session_id
                HAVING period(min(event_at))<>period(max(event_at)))
        """)
        print("Session funnel:",db.execute("SELECT outcome,count(*) FROM shopping_sessions GROUP BY 1").fetchall())
        counts = dict(db.execute("SELECT event,count(*) FROM events GROUP BY event").fetchall())
        print("Events:", counts, "total:",sum(counts.values()))
        print("Items, units:",row("SELECT count(*),sum(quantity) FROM order_items"))
        print("Buyers, cancellations, first/last:",row("""
            SELECT count(distinct customer_id),count(cancelled_at),min(ordered_at),max(ordered_at)
            FROM orders"""))
        print("Checkout splits:",db.execute("SELECT period(ordered_at),count(*) FROM orders GROUP BY 1").fetchall())
        print("Net sales by month:",row("SELECT count(*) FROM monthly_sales")[0],"months")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Check existing files without regenerating")
    parser.add_argument("--behavior",action="store_true",help="Generate the separate Phase 7.2 dataset")
    parser.add_argument("--journeys",action="store_true",help="Generate Phase 7.6 comparison shopping visits")
    args = parser.parse_args()
    if args.journeys:
        args.behavior = True
    output = DATA/"journeys" if args.journeys else DATA/"behavior" if args.behavior else OUT
    if args.check:
        audit(output)
    else:
        staging = DATA/("building_journeys" if args.journeys else "building_behavior" if args.behavior else "building")
        if output.exists():
            raise SystemExit("Dataset exists. Use --check or move the existing dataset before rebuilding.")
        staging.mkdir(parents=True,exist_ok=True)
        build(staging,args.behavior,args.journeys)
        audit(staging)
        staging.rename(output)
