"""Run python -m pipelines.synthetic --journeys then python -m pipelines.benchmark.
Public sources: D. Chen, UCI Online Retail https://doi.org/10.24432/C5BW33
and 84.51° Complete Journey via https://bradleyboehmke.github.io/completejourney/
No checkout order is inferred from transaction file row order.
"""
import json
from urllib.request import urlretrieve

import duckdb
import numpy as np
import lightgbm as lgb
import pandas as pd
from scipy.sparse import csr_matrix
from pipelines.synthetic import DATA, connect

MODELS = DATA.parent/"models"
REPORTS = DATA.parent/"reports"
TRIALS = DATA.parent/"experiments/ranking_trials"

def report_path(name):
    folder = REPORTS if name in {"balanced","retail","grocery"} else TRIALS
    return folder/(name+".json")

WIDTH = 300
SOURCES = {"retail":("retail.zip","https://archive.ics.uci.edu/static/public/352/online+retail.zip"),
           "grocery":("transactions.rds","https://raw.githubusercontent.com/bradleyboehmke/completejourney/master/data/transactions.rds")}

def transactions(source):
    """Local public downloads. Keep only pseudonymous basket and item keys, and time."""
    from zipfile import ZipFile
    import polars as pl
    import pyreadr
    if source=="retail":
        with ZipFile(DATA/"retail.zip") as z:
            table = pl.read_excel(z.read("Online Retail.xlsx"),
                                  schema_overrides={"InvoiceNo":pl.String,"StockCode":pl.String})
        clean = table.filter(pl.col("CustomerID").is_not_null() & (pl.col("Quantity")>0) &
                             (pl.col("UnitPrice")>0) & ~pl.col("InvoiceNo").str.starts_with("C") &
                             pl.col("StockCode").str.contains(r"^[0-9]{5}"))
        return clean.select("CustomerID","InvoiceNo","StockCode","InvoiceDate").to_pandas()
    cols = ["household_id","basket_id","product_id","week","quantity"]
    table = pyreadr.read_r(str(DATA/"transactions.rds"))[None]
    return table.loc[table.quantity>0,cols[:-1]]


def prepare(db,source):
    if source=="journeys":
        db.execute("""CREATE TEMP TABLE catalog AS SELECT asin,category_id,price_paise,
            (row_number() OVER(ORDER BY asin)-1)::INT sku FROM products""")
        db.execute("""CREATE TEMP TABLE sales AS SELECT customer_id buyer,order_id basket,sku,
            ordered_at stamp FROM purchases JOIN catalog USING(asin)""")
        return ["2026-06-01","2026-08-01","2026-10-01","2026-12-01"]
    filename,url = SOURCES[source]
    if not (DATA/filename).exists():
        urlretrieve(url,DATA/filename)
    table = transactions(source)
    table.columns = ["customer","invoice","product","sold"]
    db.register("table_data",table)
    # Integer IDs only index sparse matrices. Never use ID values as features.
    db.execute("""CREATE TEMP TABLE sales AS WITH lines AS (
        SELECT customer,invoice,product,max(sold) OVER(PARTITION BY customer,invoice) stamp FROM table_data)
        SELECT DISTINCT (dense_rank() OVER(ORDER BY customer))::INT buyer,
        (dense_rank() OVER(ORDER BY customer,invoice))::INT basket,
        (dense_rank() OVER(ORDER BY product)-1)::INT sku,stamp FROM lines""")
    db.unregister("table_data")
    return [25,36,44,54] if source=="grocery" else ["2011-06-01","2011-09-01","2011-10-15","2011-12-10"]


def browsing(db,sample):
    db.register("selected",pd.DataFrame({"basket":[r[0] for r in sample]}))
    rows = db.execute("""WITH visits AS (
        SELECT basket,session_id,ordered_at FROM selected JOIN orders ON order_id=basket),
        anchor AS (SELECT session_id,min(event_at) cutoff,arg_min(asin,event_at) product
            FROM events JOIN visits USING(session_id) WHERE event='add' GROUP BY session_id)
        SELECT basket,a.sku,list(v.sku ORDER BY e.event_at) FILTER(WHERE e.event='view'),
            list(e.category_id ORDER BY e.event_at) FILTER(WHERE e.event='search')
        FROM visits JOIN anchor USING(session_id) JOIN catalog a ON a.asin=product
        JOIN events e ON e.session_id=visits.session_id AND e.event_at<cutoff
        LEFT JOIN catalog v ON v.asin=e.asin
        WHERE cutoff<ordered_at GROUP BY basket,a.sku""").fetchall()
    db.unregister("selected")
    return {order:(anchor,views,searches or []) for order,anchor,views,searches in rows}


def sparse(rows,cols,shape):
    return csr_matrix((np.ones(len(rows),"f"),(rows,cols)),shape=shape)


def aggregates(o,i,size):
    baskets = sparse(o,i,(o.max()+1,size))
    graph = (baskets.T@baskets).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    pop = np.bincount(i,minlength=size)
    return pop,graph


def category_pools(cat,pop):
    popular = np.argsort(-pop,kind="stable")
    return [popular[cat[popular]==c][:140] for c in range(cat.max()+1)]


def relative_prices(cat,price):
    mean = np.bincount(cat,weights=np.log(price))/np.maximum(1,np.bincount(cat))
    return (np.log(price)-mean[cat]).astype("f")


def export_live(name="journeys",wide=False):
    """Ship only aggregate history and the catalog-compatible model, no customer records."""
    report = json.loads((report_path(name)).read_text())
    model = (MODELS/("session.txt" if name=="balanced" else name+".txt")).read_text()
    with connect(DATA/"journeys") as db:
        prepare(db,"journeys")
        catalog = db.execute("SELECT asin,category_id,price_paise FROM catalog ORDER BY sku").df()
        o,i,t = db.execute("""SELECT basket,sku,stamp FROM sales
            WHERE stamp < CAST(? AS TIMESTAMP) - INTERVAL 1 DAY ORDER BY stamp,basket,sku""",
            [report["windows"][2]]).fetchnumpy().values()
    pop,graph = aggregates(o,i,len(catalog))
    cat = catalog.category_id.to_numpy()
    by_cat = sparse(o,cat[i],(o.max()+1,cat.max()+1))
    cats = (by_cat.T@by_cat).toarray()
    cats[np.diag_indices_from(cats)] -= np.bincount(cat[i],minlength=len(cats))
    missions = (by_cat.T@sparse(o,i,(o.max()+1,len(cat)))).tocsr()
    width = 900 if wide else WIDTH
    pools = np.full((len(cats),width),-1,dtype="i4")
    for c in range(len(cats)):
        row = missions.getrow(c)
        keys = row.indices[np.argsort(-row.data,kind="stable")[:width]]
        pools[c,:len(keys)] = keys
    temp = MODELS/"live.tmp.npz"
    extra = {}
    if name in ("session","balanced"):
        extra.update(category=cat,relative=relative_prices(cat,catalog.price_paise.to_numpy()))
    if name in ("discovery","session","balanced"):
        rp,rg = recent(o,i,t,len(cat),report["windows"][2])
        extra.update(rpop=rp,rptr=rg.indptr,rids=rg.indices,rpairs=rg.data)
        if wide:
            extra["by_category"] = np.array([np.pad(k,(0,140-len(k)),constant_values=-1)
                                              for k in category_pools(cat,pop)])
    np.savez_compressed(temp,model=model,asin=catalog.asin.to_numpy(dtype=str),pop=pop,**extra,
                        ptr=graph.indptr,ids=graph.indices,pairs=graph.data,cats=cats,pools=pools)
    temp.replace(MODELS/"live.npz")


def recent(o,i,t,size,start):
    mask = t >= np.datetime64(start)-np.timedelta64(46,"D")
    return aggregates(o[mask],i[mask],size)


def batch(db,source,start,end,limit,offset=0,trend=False,width=WIDTH,enhanced=False):
    session = source=="journeys"
    embargo = " - INTERVAL 1 DAY" if session else ""
    hist = db.execute("SELECT buyer,basket,sku,stamp FROM sales WHERE stamp < ?"+embargo+
                      " ORDER BY stamp,basket,sku",[pd.Timestamp(start) if session else start]).fetchnumpy()
    sample = db.execute("""SELECT basket,buyer,list(sku ORDER BY hash(sku,basket,76))
        FROM sales WHERE stamp>=? AND stamp<? GROUP BY basket,buyer HAVING count(*)>1
        ORDER BY hash(basket,76),basket LIMIT ? OFFSET ?""",[start,end,limit,offset]).fetchall()
    assert sample and not np.intersect1d(hist["basket"],[r[0] for r in sample]).size
    prefix = browsing(db,sample) if session else {}
    size = db.execute("SELECT max(sku)+1 FROM "+("catalog" if session else "sales")).fetchone()[0]
    buyers = np.array([r[1] for r in sample])
    u,o,i = (hist[k] for k in ("buyer","basket","sku"))
    shape = (max(u.max(),buyers.max())+1,size)
    user = sparse(u,i,shape)
    pop,graph = aggregates(o,i,size)
    head = np.argsort(-pop)[:width+1]
    assert pop[head[-1]]>0
    if session:
        cat,price = db.execute("SELECT category_id,price_paise FROM catalog ORDER BY sku").fetchnumpy().values()
        by_cat = sparse(o,cat[i],(o.max()+1,cat.max()+1))
        cats = (by_cat.T@by_cat).toarray()
        cats[np.diag_indices_from(cats)] -= np.bincount(cat[i],minlength=len(cats))
        missions = (by_cat.T@sparse(o,i,(o.max()+1,size))).tocsr()
        interests = sparse(u,cat[i],(shape[0],len(cats)))
        if width>WIDTH:
            pools = category_pools(cat,pop)
    def row(m,k):
        sl = slice(m.indptr[k],m.indptr[k+1])
        return m.indices[sl],m.data[sl]
    def best(keys,scores,n):
        return keys[np.argsort(-scores,kind="stable")[:n]]
    ids = np.empty((len(sample),width),"i4")
    anchors,targets,repeats = [],[],[]
    context = np.zeros((len(sample),width,4),"f")
    extra = {}
    if enhanced:
        from backend.agent import session_features
        profile = dict(category=cat,relative=relative_prices(cat,price),pop=pop,
                       ptr=graph.indptr,ids=graph.indices,pairs=graph.data)
    for j,(order,buyer,items) in enumerate(sample):
        a,views,search = prefix[order] if session else (items[0],[],[])
        assert a in items and (not session or views[-1]==a)
        anchors.append(a)
        truth = np.asarray([v for v in items if v!=a])
        targets.append(truth)
        hx,hv = row(user,buyer)
        repeats.append(np.isin(truth,hx).sum())
        px,pv = row(graph,a)
        options = [*views,*best(hx,hv,90),*best(px,pv,75),*best(px,pv/np.sqrt(1+pop[px]),60)]
        if session:
            mx,mv = row(missions,cat[a])
            mission = best(mx,mv,width)
            options.extend(mission[:WIDTH])
        options.extend(head[:WIDTH+1])
        if width>WIDTH:
            options = [v for v in dict.fromkeys(options) if v!=a][:WIDTH]
            for c in dict.fromkeys([*search,*cat[views]]):
                options.extend(pools[c])
            options.extend(mission)
            options.extend(head)
        ids[j] = [v for v in dict.fromkeys(options) if v!=a][:width]
        if session:
            k = ids[j]
            context[j,:,0] = np.isin(k,views)
            context[j,:,1] = np.isin(cat[k],search)
            context[j,:,2] = np.isin(cat[k],cat[views])
            context[j,:,3] = np.isin(k,views)*len(views)
            if enhanced:
                for key,value in session_features(k,a,views,hx,hv,profile).items():
                    if key not in extra:
                        extra[key] = np.empty(ids.shape,"f")
                    extra[key][j] = value
    a = np.array(anchors)
    assert not (ids==a[:,None]).any() and (np.diff(np.sort(ids,axis=1))>0).all()
    def get(m,r,k):
        return np.asarray(m[r.repeat(width),k.ravel()]).reshape(ids.shape)
    past = get(user,buyers,ids)
    pair = get(graph,a,ids)
    counts = np.bincount(u,minlength=shape[0])[buyers,None]
    values = dict(pop=np.log1p(pop[ids]),freq=past,share=past/(counts+1),activity=counts,
                  pair=pair,confidence=pair/(1+pop[a,None]),reverse=pair/(1+pop[ids]),
                  cosine=pair/np.sqrt((1+pop[a,None])*(1+pop[ids])),
                  anchor_history=np.asarray(user[buyers,a]).reshape(-1,1))
    if session:
        values.update(mission=cats[cat[a,None],cat[ids]],interest=get(interests,buyers,cat[ids]),
                      same_category=cat[ids]==cat[a,None],price_gap=abs(np.log(price[ids]/price[a,None])),
                      viewed=context[:,:,0],searched=context[:,:,1],browsed=context[:,:,2],depth=context[:,:,3])
    if trend:
        rp,rg = recent(o,i,hist["stamp"],size,start)
        values.update(recent_pop=np.log1p(rp[ids]),recent_pair=get(rg,a,ids),
                      momentum=rp[ids]/(1+pop[ids]),anchor_momentum=rp[a,None]/(1+pop[a,None]),
                      view_count=np.array([len(prefix[r[0]][1]) for r in sample])[:,None],
                      price_ratio=np.log(price[ids]/price[a,None]))
    values.update(extra)
    x = np.empty((*ids.shape,len(values)),"f")
    for j,v in enumerate(values.values()):
        x[:,:,j] = v
    y = np.array([np.isin(k,t) for k,t in zip(ids,targets)])
    print(source,start,len(sample),"baskets",flush=True)
    return dict(x=x,y=y,fields=list(values),ids=ids,n=np.array(list(map(len,targets))),seen=past>0,
                repeats=sum(repeats),per_basket=np.array(repeats),catalog=size if session else int((pop>0).sum()),
                category=cat if session else None,price=price if session else None,targets=targets,
                orders=np.array([r[0] for r in sample]))

def score(d,raw):
    ids,y,n = d["ids"],d["y"],d["n"]
    pick = np.argsort(-raw,axis=1,kind="stable")[:,:10]
    items,hits,seen = [np.take_along_axis(v,pick,axis=1) for v in (ids,y,d["seen"])]
    count = hits.sum(1)
    discount = 1/np.log2(np.arange(2,12))
    ideal = np.minimum(n,10)
    values = dict(precision=hits.mean(),recall=(count/n).mean(),hit_rate=(count>0).mean(),
                  ndcg=((hits@discount)/discount.cumsum()[ideal-1]).mean(),
                  mrr=(hits/np.arange(1,11)).max(1).mean(),
                  repeat_recall=(hits&seen).sum()/max(1,d["repeats"]),
                  discovery_recall=(hits&~seen).sum()/max(1,n.sum()-d["repeats"]),
                  candidate_recall=(y.sum(1)/n).mean(),coverage=len(np.unique(items))/d["catalog"])
    cat,price = d["category"],d["price"]
    if cat is not None:
        values["category_diversity"] = (1+(np.diff(np.sort(cat[items],axis=1))!=0).sum(1)).mean()/10
    maximum = dict.fromkeys(values,1.)
    maximum.update(precision=ideal.mean()/10,recall=(ideal/n).mean(),
                   coverage=min(1.,items.size/d["catalog"]),candidate_recall=(np.minimum(n,WIDTH)/n).mean())
    fractions = {k:float(v/maximum[k]) for k,v in values.items()}
    report = dict(at_10={k:float(v) for k,v in values.items()},maxima=maximum,fraction=fractions,
                  met=[k for k,v in fractions.items() if v>=.60])
    if cat is not None:
        # A one-to-one substitute proxy, never counted as an exact sale.
        from scipy.optimize import linear_sum_assignment
        matched = 0
        for rec,target in zip(items,d["targets"]):
            match = (cat[rec,None]==cat[target]) & (abs(price[rec,None]/price[target]-1)<=.25)
            matched += int(match[linear_sum_assignment(-match.astype(int))].sum())
        report["category_price_proxy_recall"] = float(matched/n.sum())
    return report


def capacity(report,counts):
    # Even a perfect top ten cannot contain more than ten repeated or new items.
    for key,sizes in zip(("repeat_recall","discovery_recall"),counts):
        limit = float(np.minimum(sizes,10).sum()/max(1,sizes.sum()))
        for kind in ("model","baseline"):
            r = report[kind]
            r["maxima"][key] = limit
            r["fraction"][key] = r["at_10"][key]/limit if limit else None
            r["met"] = [k for k,v in r["fraction"].items() if v is not None and v>=.6]


def retrieval():
    """Compare frozen rankers on identical baskets, preserving the old candidate prefix."""
    output = TRIALS/"retrieval.json"
    if output.exists():
        return json.loads(output.read_text())["promote"]
    models = [lgb.Booster(model_file=str(MODELS/(k+".txt"))) for k in ("journeys","discovery")]
    report = {}
    with connect(DATA/"journeys") as db:
        db.execute("SET enable_progress_bar=false")
        cuts = prepare(db,"journeys")
        for stage,start,end,n,offset in [("validation",*cuts[1:3],2000,4000),("test",*cuts[2:],6000,12000)]:
            data = batch(db,"journeys",start,end,n,offset,True,900)
            results = {}
            for name,model,w in [("original",models[0],WIDTH),("recent",models[1],WIDTH),("wide",models[1],900)]:
                assert model.feature_name()==data["fields"][:model.num_feature()]
                subset = {**data,**{k:data[k][:,:w] for k in ("ids","y","seen")}}
                raw = np.vstack([model.predict(x[:,:w,:model.num_feature()].reshape(-1,model.num_feature()),
                                num_threads=3).reshape(-1,w) for x in np.array_split(data["x"],20)])
                metrics = score(subset,raw)["at_10"]
                metrics["unseen_retrieved"] = int((subset["y"]&~subset["seen"]).sum())
                metrics["unseen_total"] = int(data["n"].sum()-data["repeats"])
                results[name] = metrics
            report[stage] = dict(baskets=n,offset=offset,**results)
            if stage=="validation":
                base = results["recent"]
                report["promote"] = bool(metrics["discovery_recall"]>base["discovery_recall"]
                    and metrics["ndcg"]>=.99*base["ndcg"] and metrics["repeat_recall"]>=.98*base["repeat_recall"])
            print(stage,results,flush=True)
            del data,subset
    output.write_text(json.dumps(report,indent=2))
    return report["promote"]


def balance():
    """Tune a repeat-item penalty on a disjoint validation slice, leaving unseen scores intact."""
    path = report_path("balanced")
    if path.exists():
        return
    old,new = [lgb.Booster(model_file=str(MODELS/f"{name}.txt")) for name in ("discovery","session")]
    report = json.loads((TRIALS/"session.json").read_text())
    with connect(DATA/"journeys") as db:
        db.execute("SET enable_progress_bar=false")
        cuts = prepare(db,"journeys")
        def predictions(start,end,n,offset):
            d = batch(db,"journeys",start,end,n,offset,True,enhanced=True)
            def predict(model):
                assert d["fields"][:model.num_feature()]==model.feature_name()
                x = d["x"][:,:,:model.num_feature()].reshape(-1,model.num_feature())
                return model.predict(x,num_threads=3).reshape(d["y"].shape)
            return d,predict(old),predict(new)
        val,prev,raw = predictions(*cuts[1:3],4000,10000)
        before = score(val,prev)["fraction"]
        trials = {p:score(val,np.where(val["seen"],p*raw,raw))["fraction"]
                  for p in (.95,.9,.85,.8,.7,.6,.5)}
        # Require discovery gains and protect every other accuracy metric.
        eligible = [p for p,v in trials.items() if v["discovery_recall"]>before["discovery_recall"]
                    and all(v[k]>=before[k]-.003 for k in ("ndcg","mrr","precision","recall","repeat_recall","hit_rate"))]
        chosen = max(eligible or trials,key=lambda p:sum(min(.6,v) for v in trials[p].values()))
        print("Validation",before,trials[chosen],chosen,bool(eligible),flush=True)
        if not eligible:
            path.write_text(json.dumps(dict(promote=False,validation_previous=before,validation=trials),indent=2))
            return
        del val,prev,raw
        test,prev,raw = predictions(*cuts[2:],6000,24000)
        assert len(test["orders"])==6000
        report.update(offset=24000,validation_offset=10000,targets=int(test["n"].sum()),
                      repeat_multiplier=chosen,promote=True,previous=score(test,prev),
                      validation_previous=before,validation=trials,
                      model=score(test,np.where(test["seen"],chosen*raw,raw)),
                      baseline=score(test,test["x"][:,:,4]),unseen=int(test["n"].sum()-test["repeats"]),
                      retrieved_unseen=int((test["y"]&~test["seen"]).sum()),
                      target_view_rate=float(((test["x"][:,:,13]>0)&test["y"]).sum()/test["n"].sum()))
        capacity(report,(test["per_basket"],test["n"]-test["per_basket"]))
        # The application already filters out previously purchased products.
        path.write_text(json.dumps(report,indent=2))
        print("Test",report["previous"]["fraction"],report["model"]["fraction"])


def benchmark(source,trend=False,enhanced=False):
    name = "session" if enhanced else "discovery" if trend else source
    result = report_path(name)
    if result.exists():
        print(source,"already scored",flush=True)
        return
    session = source=="journeys"
    with (connect(DATA/"journeys") if session else duckdb.connect(config={"threads":3})) as db:
        db.execute("SET enable_progress_bar=false")
        cuts = prepare(db,source)
        train = batch(db,source,*cuts[:2],18000 if trend else 12000,trend=trend,enhanced=enhanced)
        validation = batch(db,source,*cuts[1:3],4000,offset=6000 if enhanced else 0,trend=trend,enhanced=enhanced)
        assert not np.intersect1d(train["orders"],validation["orders"]).size
        x,y = train["x"],train["y"]
        # Keep every positive and hard negatives. Correct for uniform negative subsampling.
        retain = y | train["seen"] | (x[:,:,4]>=3)
        if session:
            retain |= x[:,:,train["fields"].index("viewed")]>0
        use = retain | (np.random.default_rng(76).random(y.shape)<.12)
        dataset = lgb.Dataset(x[use],label=y[use],weight=np.where(retain[use],1.,1/.12),
                              feature_name=train["fields"])
        model = lgb.train(dict(objective="binary",num_leaves=23,learning_rate=.08,
                               min_data_in_leaf=70,num_threads=3,deterministic=True,
                               force_col_wise=True,verbosity=-1,seed=76),dataset,num_boost_round=125)
        def predict(data,rounds):
            assert model.feature_name()==data["fields"]
            features = data["x"].reshape(-1,model.num_feature())
            return model.predict(features,num_iteration=rounds,num_threads=3).reshape(data["y"].shape)
        trials = {r:score(validation,predict(validation,r))["fraction"] for r in [40,80,125]}
        chosen = max(trials,key=lambda r:sum(min(.60,v) for v in trials[r].values()))
        if trend:
            old = lgb.Booster(model_file=str(MODELS/("discovery.txt" if enhanced else "journeys.txt")))
            def baseline(d):
                assert old.feature_name()==d["fields"][:old.num_feature()]
                return old.predict(d["x"][:,:,:old.num_feature()].reshape(-1,old.num_feature()),
                                   num_threads=3).reshape(d["y"].shape)
            before = score(validation,baseline(validation))["fraction"]
            eligible = [r for r,v in trials.items() if v["ndcg"]>=.99*before["ndcg"]
                        and v["repeat_recall"]>=.98*before["repeat_recall"]]
            chosen = max(eligible or trials,key=lambda r:trials[r]["discovery_recall"])
            promote = chosen in eligible and trials[chosen]["discovery_recall"]>before["discovery_recall"]
            if enhanced:
                def objective(metrics):
                    return sum(min(.6,v) for v in metrics.values())
                chosen = max(eligible or trials,key=lambda r:objective(trials[r]))
                promote = (chosen in eligible and objective(trials[chosen])>objective(before)
                           and trials[chosen]["discovery_recall"]>=before["discovery_recall"])
            print("Validation",before,trials[chosen],promote,flush=True)
        model.save_model(str(MODELS/(name+".txt")),num_iteration=chosen)
        previous = np.r_[train["orders"],validation["orders"]]
        sizes = [len(train["n"]),len(validation["n"])]
        del x,y,train,validation,dataset
        offset = 18000 if enhanced else 6000 if trend else 0
        test = batch(db,source,*cuts[2:],6000,offset=offset,trend=trend,enhanced=enhanced)
        assert not np.intersect1d(previous,test["orders"]).size
        report = dict(source=source,anchor="first_add" if session else "random_item",
                      windows=cuts,baskets=sizes+[len(test["n"])],targets=int(test["n"].sum()),
                      catalog=test["catalog"],rounds=chosen,validation=trials,
                      baseline=score(test,test["x"][:,:,4]),model=score(test,predict(test,chosen)))
        if trend:
            unseen = int(test["n"].sum()-test["repeats"])
            report.update(offset=offset,previous=score(test,baseline(test)),validation_previous=before,
                          promote=promote,unseen=unseen,
                          retrieved_unseen=int((test["y"]&~test["seen"]).sum()))
            print("Previous",report["previous"]["fraction"],report["retrieved_unseen"],unseen)
        if session:
            views = test["x"][:,:,test["fields"].index("viewed")]>0
            report["target_view_rate"] = float((views&test["y"]).sum()/test["n"].sum())
        capacity(report,(test["per_basket"],test["n"]-test["per_basket"]))
        result.write_text(json.dumps(report,indent=2))
        print(source,report["model"]["fraction"],flush=True)


if __name__=="__main__":
    import sys
    for folder in (DATA,MODELS,REPORTS,TRIALS):
        folder.mkdir(parents=True,exist_ok=True)
    session_run = "--session" in sys.argv or "--balance" in sys.argv
    if session_run:
        benchmark("journeys",True,True)
    if "--balance" in sys.argv:
        balance()
    elif "--discovery" in sys.argv:
        benchmark("journeys",True)
        if json.loads((TRIALS/"discovery.json").read_text())["promote"]:
            retrieval()
    elif not session_run:
        for source in ("retail","grocery","journeys"):
            benchmark(source)
    for name in ("balanced","session","discovery"):
        path = report_path(name)
        if path.exists() and json.loads(path.read_text())["promote"]:
            wide = name=="discovery" and (TRIALS/"retrieval.json").exists() and json.loads((TRIALS/"retrieval.json").read_text())["promote"]
            export_live(name,wide)
            break
    else:
        export_live()

