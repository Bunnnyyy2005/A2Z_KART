"""Offline next-item recommendations. Run python -m pipelines.ml after synthetic.py.

Reveal one random product in a multi-item order and predict the other ASINs.
An entire two-month window uses history frozen before that window. No target
items are injected into the shortlist. Repeated purchases are eligible.
"""
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from mlxtend.frequent_patterns import fpgrowth
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.preprocessing import normalize

from pipelines.synthetic import OUT, TRAIN_END, VALID_END, connect

DEST = OUT.parent.parent / "experiments/ranking"
SEED, WIDTH = 42, 300
WINDOWS = [("train","2026-06-01",TRAIN_END,20000),
           ("validation",TRAIN_END,VALID_END,4000),
           ("test",VALID_END,"2026-12-01",12000)]
FEATURES = ["popularity","user_cosine","basket_count","rule_confidence","rule_lift",
            "same_department","same_category","price_gap","price","prior_purchases",
            "category_share","department_share","usual_price_gap","history_length",
            "tier_frequency","relative_price","tier_affinity","cart_frequency","view_frequency",
            "als_user","als_anchor","tier_score","anchor_category_support"]


def implicit_als(matrix, dim=12):
    """Confidence-weighted implicit ALS. Solve the normal equations in small batches."""
    matrix.data = 8*np.log1p(matrix.data)
    transpose = matrix.T.tocsr()
    def solve(x, fixed):
        gram = fixed.T@fixed + np.eye(dim,dtype="f")*.8
        outer = (fixed[:,:,None]*fixed[:,None,:]).reshape(len(fixed),-1)
        result = np.empty((x.shape[0],dim),dtype="f")
        for i in range(0,len(result),4096):
            part = x[i:i+4096]
            a = gram+(part@outer).reshape(-1,dim,dim)
            part.data += 1
            result[i:i+4096] = np.linalg.solve(a,(part@fixed)[:,:,None])[:,:,0]
        return result
    factors = np.random.default_rng(SEED).normal(0,.025,(matrix.shape[1],dim)).astype("f")
    for _ in range(5):
        users = solve(matrix,factors)
        factors = solve(transpose,users)
    return users,factors


def profiles(db,begin,department,prices,item,user):
    # Ignore current-window interactions, including all views of the target basket.
    events = db.execute("""SELECT customer_id,sku,
            countif(event='add')::INTEGER AS adds,countif(event='view')::INTEGER AS views,
            countif(event='remove')::INTEGER AS removed
        FROM events JOIN inventory USING(asin)
        WHERE event_at < CAST(? AS TIMESTAMP)-INTERVAL 2 MINUTE
        GROUP BY customer_id,sku""",[begin]).fetchnumpy()
    sku,uid = events["sku"],events["customer_id"]
    added = events["adds"]-events["removed"]
    weight = (.08*events["views"]+.6*added).astype("f")
    size = len(prices)
    matrix = csr_matrix((weight,(uid,sku)),shape=(100001,size))
    matrix += csr_matrix((np.ones(len(user),"f"),(user,item)),shape=matrix.shape)
    # Normalize spending within department. A cheap laptop can cost more than premium socks.
    price = np.log1p(prices)
    d = department[item]
    mean = np.bincount(d,weights=price[item])/np.bincount(d)
    residual = price-mean[department]
    spend = np.asarray(matrix@residual).ravel()/(1+np.asarray(matrix.sum(axis=1)).ravel())
    tier = np.digitize(spend,[-.12,.27])
    counts = np.bincount(sku+size*tier[uid],weights=added,minlength=size*3).reshape(3,size)
    counts += np.bincount(item+size*tier[user],minlength=size*3).reshape(3,size)
    carts = counts.sum(axis=0)
    views = np.bincount(sku,weights=events["views"],minlength=size)
    del events,sku,uid,weight,added
    users,items = implicit_als(matrix)
    return counts,carts,views,spend,residual,users,items


def mixture(db,begin,catalog,data):
    """EM for latent spending groups, conditional on department. Only historical adds."""
    dept = catalog[1]
    history = db.execute("""SELECT customer_id,sku FROM events JOIN inventory USING(asin)
        WHERE event='add' AND event_at<CAST(? AS TIMESTAMP)-INTERVAL 2 MINUTE
        ORDER BY session_id,event_at""",[begin]).fetchnumpy()
    u,i = history["customer_id"],history["sku"]
    matrix = csr_matrix((np.ones(len(i)),(u,i)),shape=(100001,len(dept)))
    prices = np.log1p(catalog[2])
    offset = prices-(np.bincount(dept[i],weights=prices[i])/np.bincount(dept[i]))[dept]
    score = (matrix@offset)/(np.asarray(matrix.sum(axis=1)).ravel()+1)
    membership = softmax(-6*(score[:,None]-[-.45,.05,.55])**2,axis=1)
    for _ in range(10):
        freq = (matrix.T @ membership)+.25
        sums = np.stack([np.bincount(dept,weights=column) for column in freq.T],axis=1)
        prob = freq/sums[dept]
        prior = np.log(membership.mean(axis=0))
        likelihood = matrix@np.log(prob)
        membership = softmax(prior+likelihood,axis=1)
    anchors = data["anchors"]
    weights = softmax(prior+likelihood[data["shoppers"]]+np.log(prob[anchors]),axis=1)
    ids = data["ids"]
    relevance = np.einsum("ij,ikj->ik",weights,prob[ids])
    # Back off for category pairs crossing department boundaries.
    return np.log(relevance)+20*(dept[ids]==dept[anchors,None])


def rules(orders, categories, labels):
    """FP-Growth on a reproducible sample of complete historical category baskets."""
    unique = np.unique(orders)
    sample = np.sort(np.random.default_rng(SEED).choice(unique,min(75000,len(unique)),replace=False))
    keep = np.isin(orders,sample)
    size = int(categories.max())+1
    matrix = np.zeros((len(sample),size),bool)
    matrix[np.searchsorted(sample,orders[keep]),categories[keep]] = True
    freq = fpgrowth(pd.DataFrame(matrix), min_support=.0005, max_len=2)
    support = dict(zip(freq.itemsets,freq.support))
    confidence = np.zeros((size,size))
    lift = np.zeros_like(confidence)
    rows = []
    for pair,s in support.items():
        if len(pair)!=2:
            continue
        for a,b in (tuple(pair),tuple(pair)[::-1]):
            confidence[a,b] = s/support[frozenset([a])]
            lift[a,b] = confidence[a,b]/support[frozenset([b])]
            rows.append((a,b,labels[a],labels[b],s,confidence[a,b],lift[a,b]))
    result = pd.DataFrame(rows,columns=["source_id","target_id","source","target","support","confidence","lift"])
    result.sort_values("lift",ascending=False).to_csv(DEST/"rules.csv",index=False)
    print("FP-Growth:",len(sample),"baskets,",len(rows),"directed rules",flush=True)
    return confidence,lift


def top(indices, scores, k):
    # Break ties consistently even for singletons.
    return indices[np.lexsort((indices,-scores))[:k]]


def shortlist(history, users, items, anchors, category, department, confidence, tiers, counts):
    """Item-based collaborative filtering and co-basket retrieval in sparse blocks."""
    count = len(category)
    popularity = np.bincount(items,minlength=count)
    popular = np.argsort(-popularity)[:WIDTH+1]
    by_cat = {c:top(idx:=np.flatnonzero(category==c),popularity[idx],12) for c in np.unique(category)}
    by_dept = {(d,t):top(idx:=np.flatnonzero(department==d),score[idx],WIDTH+1)
               for d in np.unique(department) for t,score in enumerate(counts)}
    ones = np.ones(len(items),"f")
    purchases = csr_matrix((ones,(items,users)),shape=(count,100001))
    purchases.data.fill(1)
    # Limit the influence of prolific shoppers, then normalize product vectors.
    purchases.data /= np.sqrt(np.bincount(purchases.indices)[purchases.indices])
    normalize(purchases,copy=False)
    baskets = csr_matrix((ones,(items,history)),shape=(count,int(history.max())+1))
    unique, inverse = np.unique(anchors*3+tiers,return_inverse=True)
    ids = np.empty((len(unique),WIDTH),"i4")
    cos = np.zeros_like(ids,dtype="f")
    together = np.zeros_like(cos)
    pt,bt = purchases.T.tocsr(),baskets.T.tocsr()
    for start in range(0,len(unique),128):
        block = unique[start:start+128]//3
        sims = purchases[block] @ pt
        pairs = baskets[block] @ bt
        for j,anchor in enumerate(block):
            sl = slice(sims.indptr[j],sims.indptr[j+1])
            ix,values = sims.indices[sl],sims.data[sl]
            bl = slice(pairs.indptr[j],pairs.indptr[j+1])
            bx,counts = pairs.indices[bl],pairs.data[bl]
            c = category[anchor]
            related = np.argmax(confidence[c])
            options = [*popular[:11],*top(ix,values,20),*top(bx,counts,12),*by_cat[c][:5]]
            if confidence[c,related]>0:
                options.extend(by_cat[related])
            options.extend(by_dept[department[anchor],unique[start+j]%3])
            options.extend(popular)
            selected = [v for v in dict.fromkeys(options) if v!=anchor][:WIDTH]
            row = start+j
            ids[row] = selected
            for dest,keys,vals in [(cos,ix,values),(together,bx,counts)]:
                mapping = dict(zip(keys,vals))
                dest[row] = [mapping.get(k,0) for k in selected]
    return ids[inverse],cos[inverse],together[inverse],popularity


def examples(db, window, catalog, fp):
    name,begin,end,limit = window
    category,department,prices,asin,labels = catalog
    # Exclude the last two minutes so all historical cancellations are settled.
    h = db.execute("""SELECT order_id,customer_id,sku FROM purchases JOIN inventory USING(asin)
                      WHERE ordered_at < CAST(? AS TIMESTAMP)-INTERVAL 2 MINUTE""",[begin]).fetchnumpy()
    item,user = h["sku"],h["customer_id"]
    if fp is None:
        fp = rules(h["order_id"],category[item],labels)
    conf,lift = fp
    sample = db.execute("""SELECT order_id,customer_id,list(sku ORDER BY hash(sku,order_id,42)) AS basket
        FROM purchases JOIN inventory USING(asin)
        WHERE ordered_at>=? AND ordered_at<? GROUP BY order_id,customer_id HAVING count(*)>1
        QUALIFY ? OR row_number() OVER (ORDER BY hash(order_id,42)) NOT BETWEEN 6001 AND 12000
        ORDER BY hash(order_id,42) LIMIT ?""",[begin,end,name!="test",limit]).fetchall()
    shoppers = np.array([r[1] for r in sample])
    anchors = np.array([r[2][0] for r in sample])
    truth = [r[2][1:] for r in sample]
    counts,carts,views,spend,residual,uf,vf = profiles(db,begin,department,prices,item,user)
    tiers = np.digitize(.85*spend[shoppers]+.15*residual[anchors],[-.12,.27])
    print(name,"profiles ready",flush=True)
    ids,cos,pairs,pop = shortlist(h["order_id"],user,item,anchors,category,department,conf,tiers,counts)
    y = np.zeros_like(ids,dtype="i1")
    for j in range(4):
        y |= ids==np.array([t[j] if len(t)>j else -1 for t in truth])[:,None]
    assert len(sample)==limit and not (ids==anchors[:,None]).any()
    assert np.all(np.diff(np.sort(ids),axis=1)>0)
    uid = shoppers[:,None]
    history = np.bincount(user,minlength=100001)[uid]
    price = np.log1p(prices)
    typical = np.bincount(user,weights=price[item],minlength=100001)[uid]/np.maximum(1,history)
    a,b = category[anchors,None],category[ids]
    def frequency(field):
        matrix = csr_matrix((np.ones(len(item),"f"),(user,field[item])),shape=(100001,int(field.max())+1))
        # Pairwise sparse lookup. Two-dimensional indices can return a sparse
        # matrix, which NumPy would broadcast as an object during division.
        values = matrix[shoppers.repeat(WIDTH),field[ids].ravel()]
        return np.asarray(values).reshape(ids.shape)
    def similarity(factors):
        out = np.empty_like(cos)
        for start in range(0,len(ids),256):
            sl = slice(start,start+256)
            out[sl] = np.einsum("ij,ikj->ik",factors[sl],vf[ids[sl]])
        return out
    tier_count = np.log1p(counts[tiers[:,None],ids])
    features = [np.log1p(pop[ids]),cos,np.log1p(pairs),conf[a,b],np.log1p(lift[a,b]),
                department[anchors,None]==department[ids],a==b,abs(price[anchors,None]-price[ids]),
                price[ids],frequency(np.arange(len(category))),frequency(category)/np.maximum(1,history),
                frequency(department)/np.maximum(1,history),np.where(history,abs(price[ids]-typical),0),
                np.broadcast_to(np.log1p(history),ids.shape),tier_count,residual[ids],
                tier_count-np.log1p(carts[ids]),np.log1p(carts[ids]),np.log1p(views[ids]),
                similarity(uf[shoppers]),similarity(vf[anchors]),np.broadcast_to(spend[uid],ids.shape),
                np.bincount(category[item])[a]+np.zeros_like(cos)]
    x = np.stack(features,axis=-1,dtype="f",casting="unsafe").reshape(-1,len(FEATURES))
    print(name,len(sample),"queries,",y.sum(),"retrieved positives",flush=True)
    result = dict(x=x,y=y,ids=ids,n=np.array(list(map(len,truth))),anchors=anchors,
                  shoppers=shoppers,truth=truth)
    if name=="train":
        # Preserve positives, the hardest negatives and a uniform sample of the tail.
        mask = y.any(axis=1)
        priority = np.random.default_rng(SEED).random(y[mask].shape)
        priority[:,:64]+=2
        priority+=4*y[mask]
        rows,cols = np.nonzero(mask)[0][:,None],np.argsort(-priority)[:,:96]
        assert y[rows,cols].sum()==y.sum()
        result = dict(x=x.reshape(limit,WIDTH,-1)[rows,cols].reshape(-1,len(FEATURES)),y=y[rows,cols])
    return result,fp


def ranking(data,scores,k=10):
    order = np.argsort(-scores.reshape(data["y"].shape),axis=1,kind="stable")[:,:k]
    return tuple(np.take_along_axis(data[key],order,axis=1) for key in ("y","ids"))


def metrics(data,scores,catalog,k=10):
    hits,selected = ranking(data,scores,k)
    discounts = 1/np.log2(np.arange(k)+2)
    ideal = discounts.cumsum()[np.minimum(data["n"],k)-1]
    n = hits.sum(axis=1)
    return {"precision":float(hits.mean()),"recall":float(np.mean(n/data["n"])),
            "ndcg":float(np.mean((hits@discounts)/ideal)),
            "mrr":float((hits/np.arange(1,k+1)).max(axis=1).mean()),
            "hit_rate":float((n>0).mean()),
            "catalog_coverage":len(np.unique(selected))/len(catalog[0]),
            "category_diversity":float((1+(np.diff(np.sort(catalog[0][selected],axis=1))!=0).sum(axis=1)).mean()/k)}


def train(data, params):
    # Queries with constant labels have no ranking gradients. Keep them for evaluation.
    use = data["y"].any(axis=1)
    model = lgb.LGBMRanker(objective="lambdarank",metric="ndcg",random_state=SEED,
        n_jobs=3,verbosity=-1,deterministic=True,force_col_wise=True,**params)
    width = data["y"].shape[1]
    model.fit(data["x"][use.repeat(width)],data["y"][use].ravel(),
              group=np.full(use.sum(),width),feature_name=FEATURES)
    return model.booster_


def correct_sampling(data):
    """Approximate uniform negatives from the mixed hard/tail sample."""
    rng = np.random.default_rng(SEED)
    y = data["y"]
    # The training cache orders positives first, then up to 64 hard negatives.
    # Keep all positives and sample the remaining slots at the population ratio.
    columns = np.empty((len(y),28),int)
    for i,n in enumerate(y.sum(1)):
        hard = rng.hypergeometric(64,WIDTH-64-n,28-n)
        columns[i] = rng.permutation(np.r_[np.arange(n),n+rng.choice(64,hard,replace=False),
            64+n+rng.choice(32-n,28-n-hard,replace=False)])
    ix = np.arange(len(y))[:,None],columns
    return dict(x=data["x"].reshape(*y.shape,-1)[ix].reshape(-1,len(FEATURES)),y=y[ix])


def optimize(train_data,valid,catalog):
    y = train_data["y"]
    perm = np.random.default_rng(SEED).random(y.shape).argsort(axis=1)
    index = np.arange(len(y))[:,None],perm
    train_data = dict(y=y[index],x=train_data["x"].reshape(*y.shape,-1)[index].reshape(-1,len(FEATURES)))
    # Retrieval misses always contribute zero NDCG. Skip only their prediction cost.
    possible = valid["y"].any(axis=1)
    subset = {key:valid[key][possible] for key in ("ids","y","n")}
    x = valid["x"][possible.repeat(WIDTH)]
    def objective(trial):
        params = dict(num_leaves=trial.suggest_int("num_leaves",7,39),
                      learning_rate=trial.suggest_float("learning_rate",.025,.15,log=True),
                      min_child_samples=trial.suggest_int("min_child_samples",30,160),
                      n_estimators=trial.suggest_int("n_estimators",30,110,step=10))
        scores = train(train_data,params).predict(x,num_threads=3)
        return metrics(subset,scores,catalog)["ndcg"]*possible.mean()
    study = optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=4))
    study.enqueue_trial(dict(num_leaves=12,learning_rate=.033061864353420685,min_child_samples=37,n_estimators=100))
    study.optimize(objective,n_trials=30)
    study.trials_dataframe().to_csv(DEST/"trials.csv",index=False)
    return train(train_data,study.best_params),study


def inventory(db):
    db.execute("SET memory_limit='700MB'")
    db.execute("""CREATE TEMP TABLE inventory AS SELECT *,
                (row_number() OVER (ORDER BY asin)-1)::INTEGER AS sku FROM products""")
    frame = db.execute("SELECT * FROM inventory ORDER BY sku").df()
    return (frame.category_id.to_numpy(),pd.factorize(frame.department)[0],
            frame.price_paise.to_numpy()/100,frame.asin.to_numpy(),
            dict(zip(frame.category_id,frame.category)))


def fit(training,val,catalog):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    model,study = optimize(training,val,catalog)
    model.save_model(str(DEST/"ranker.txt"))
    scores = model.predict(val["x"],num_threads=3)
    assert np.isclose(metrics(val,scores,catalog)["ndcg"],study.best_value)
    validation = {k:metrics(val,v,catalog)["ndcg"] for k,v in score_methods(val,scores).items()}
    print("Validation NDCG@10:",validation,flush=True)
    report = {"seed":SEED,"task":"Random anchor basket completion on simulated orders",
              "windows":WINDOWS,"candidates":WIDTH,"validation":validation,
              "best_params":study.best_params,"validation_ndcg10":study.best_value,
              "validation_candidate_recall":float((val["y"].sum(1)/val["n"]).mean())}
    (DEST/"validation.json").write_text(json.dumps(report,indent=2))
    return model,report


def recalibrate(training):
    y = training["y"]
    weights = np.ones(y.shape,dtype="f")
    for i,p in enumerate(y.sum(axis=1)):
        weights[i,64+p:] = (WIDTH-64)/(32-p)
    tree = lgb.train(dict(objective="binary",num_leaves=12,learning_rate=.12,num_threads=3,
        min_data_in_leaf=1000,verbosity=-1,seed=42),
        lgb.Dataset(training["x"],label=y.flatten(),weight=weights.flatten()),num_boost_round=60)
    tree.save_model(str(DEST/"weighted.txt"))
    balanced = correct_sampling(training)
    for i,params in enumerate([dict(num_leaves=9,n_estimators=65,learning_rate=.07,min_child_samples=500),
                               dict(num_leaves=18,n_estimators=100,learning_rate=.05,min_child_samples=150)]):
        train(balanced,params).save_model(str(DEST/f"corrected{i}.txt"))


def candidates(data,em):
    predictions = {}
    for name in ["weighted","corrected0","corrected1"]:
        model = lgb.Booster(model_file=str(DEST/(name+".txt")))
        predictions[name] = model.predict(data["x"],raw_score=True,num_threads=3)
    for weight in [.25,.5,.75,1]:
        predictions[f"blend_{weight}"] = weight*em.ravel()+(1-weight)*predictions["weighted"]
    return predictions


def select(val,em,catalog,report):
    for name,pred in candidates(val,em).items():
        report["validation"][name] = metrics(val,pred,catalog)["ndcg"]
    report["selected"] = max(report["validation"],key=report["validation"].get)
    print("Selected on validation:",report["selected"],flush=True)
    return report


def score_methods(data,predictions):
    x = dict(zip(FEATURES,data["x"].T))
    return {"popularity":x["popularity"],"collaborative":x["user_cosine"],
            "fp_growth":x["rule_confidence"],"implicit_als":x["als_user"],
            "tier_popularity":x["tier_frequency"]+20*x["same_department"],
            "lambdarank":predictions}


def evaluate(test,catalog,model,report,start,em):
    predictions = model.predict(test["x"],num_threads=3)
    forecasts = score_methods(test,predictions)
    forecasts.update(candidates(test,em))
    predictions = forecasts[report["selected"]]
    paired = OUT.parent.parent/"experiments/baseline"/"final_pairs.npz"
    baseline = np.load(paired) if paired.exists() else None
    if baseline:
        for key in ("anchors","shoppers","n"):
            np.testing.assert_array_equal(test[key],baseline[key])
    for label,sl in [("original",slice(6000)),("fresh",slice(6000,None))]:
        subset = {k:test[k][sl] for k in ("ids","n","y")}
        section = {"candidate_recall":float((subset["y"].sum(1)/subset["n"]).mean())}
        for name,scores in forecasts.items():
            part = scores.reshape(-1,WIDTH)[sl]
            section[name] = {f"at_{k}":metrics(subset,part,catalog,k) for k in (5,10)}
        if baseline:
            hits,_ = ranking(subset,predictions.reshape(-1,WIDTH)[sl])
            old = baseline["hits"][sl]
            discount = 1/np.log2(np.arange(10)+2)
            ideal = discount.cumsum()[subset["n"]-1]
            delta = ((hits-old)@discount)/ideal
            # Cluster by customer for repeated test baskets.
            _,cluster = np.unique(test["shoppers"][sl],return_inverse=True)
            se = np.linalg.norm(np.bincount(cluster,weights=delta-delta.mean()))/len(delta)
            section["baseline"] = {"ndcg":float(np.mean(old@discount/ideal)),
                "precision":float(old.mean()),"recall":float((old.sum(1)/subset["n"]).mean()),
                "hit_rate":float(old.any(axis=1).mean())}
            section["ndcg_delta_95pct"] = [delta.mean()-1.96*se,delta.mean()+1.96*se]
        report[label] = section
        print(label,section[report["selected"]]["at_10"],flush=True)
    _,selected = ranking(test,predictions)
    table = pd.DataFrame({"customer_id":test["shoppers"],"anchor":catalog[3][test["anchors"]],
        "actual":[catalog[3][target].tolist() for target in test["truth"]],
        "recommendations":list(catalog[3][selected])})
    table.to_parquet(DEST/"recommendations.parquet",index=False)
    import shap
    sample = test["x"][np.random.default_rng(SEED).choice(len(predictions),2000,replace=False)]
    # Explain the tree component only. The latent mixture is not a decision tree.
    name = report["selected"]
    tree = "weighted" if name.startswith("blend_") else name if name.startswith("corrected") else "ranker"
    report["shap_component"] = tree
    model = lgb.Booster(model_file=str(DEST/(tree+".txt")))
    values = shap.TreeExplainer(model)(sample)
    np.testing.assert_allclose(values.values.sum(axis=1)+values.base_values,
                               model.predict(sample,num_threads=3,raw_score=True),atol=1e-5)
    report["mean_abs_shap"] = dict(zip(FEATURES,abs(values.values).mean(axis=0).tolist()))
    report["evaluation_seconds"] = round(perf_counter()-start,1)
    (DEST/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Done:",DEST,flush=True)


def run():
    start = perf_counter()
    DEST.mkdir(parents=True,exist_ok=True)
    with connect() as db:
        catalog = inventory(db)
        training,fp = examples(db,WINDOWS[0],catalog,None)
        val,_ = examples(db,WINDOWS[1],catalog,fp)
        model,report = fit(training,val,catalog)
        recalibrate(training)
        select(val,mixture(db,TRAIN_END,catalog,val),catalog,report)
        del training,val
        gc.collect()
        test,_ = examples(db,WINDOWS[2],catalog,fp)
        em = mixture(db,VALID_END,catalog,test)
    evaluate(test,catalog,model,report,start,em)


if __name__=="__main__":
    run()
