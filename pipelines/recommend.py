"""Run python -m pipelines.recommend with frozen ensemble and neural retrieval artifacts and behavior data.
Evaluate remaining purchases at first add separately from one random basket item.
Only the initial session prefix and embargoed history are available to the model.
"""
import torch
from torch import nn
import gc
import json
import numpy as np
import lightgbm as lgb
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.preprocessing import normalize

from pipelines.ml import inventory, metrics, ranking, top
from pipelines.synthetic import DATA, TRAIN_END, VALID_END, connect

EXPERIMENTS = DATA.parent / "experiments"
DEST = EXPERIMENTS / "behavior_ranker"
NEW = EXPERIMENTS / "ensemble"
EXTRA = ["recent_pairs","recent_lift","growth","recent_pop","category_item_count",
         "anchor_pop","conditional_pop","tier_share","relative_price_gap","user_interest",
         "anchor_interest","category_clicks","pair_share"]
WIDTH = 300
WINDOWS = [("train","2026-06-01",TRAIN_END,12000),
           ("validation",TRAIN_END,VALID_END,4000),
           ("test",VALID_END,"2026-12-01",6000)]
FEATURES = ["popularity","same_department","same_category","price_distance",
            "basket_pairs","item_cosine","category_confidence","purchases",
            "adds","views","removed","recency","anchor_repeats","department_share",
            "also_bought_together","personal_frequency",
            "same_brand","same_color","brand_history","color_history","rating"]



def prefix(db,sample,anchors):
    # Locate the first add, then restrict the feature query to strictly earlier events.
    chosen = pd.DataFrame({"order_id":[r[0] for r in sample]})
    db.register("chosen_orders",chosen)
    rows = db.execute("""
        WITH visits AS (SELECT session_id,order_id,ordered_at FROM chosen_orders JOIN orders USING(order_id)),
        first_add AS (SELECT session_id,min(event_at) AS cutoff,arg_min(asin,event_at) AS first_asin
            FROM events JOIN visits USING(session_id) WHERE event='add' GROUP BY session_id)
        SELECT order_id,a.sku,countif(e.event='search'),
               list(v.sku ORDER BY event_at) FILTER(WHERE e.event='view'),cutoff<ordered_at
        FROM visits JOIN first_add USING(session_id)
        JOIN inventory a ON a.asin=first_asin
        LEFT JOIN events e ON e.session_id=visits.session_id AND e.event_at<cutoff
        LEFT JOIN inventory v ON v.asin=e.asin
        GROUP BY order_id,a.sku,cutoff,ordered_at""").fetchall()
    db.unregister("chosen_orders")
    by_order = {order:(sku,search,views) for order,sku,search,views,valid in rows if valid}
    viewed = np.full((len(sample),4),-1,dtype="i4")
    searches = np.zeros(len(sample),"i4")
    for j,(order,_,basket) in enumerate(sample):
        sku,searches[j],views = by_order[order]
        assert sku in basket and views[-1]==sku
        anchors[j] = sku
        viewed[j,:len(views)] = views
    return viewed,searches


@torch.no_grad()
def retrieve(db,begin,model,anchors,shoppers,mission,cat,taste,prob,trends,pop):
    # Exact independent top-K scans of the whole catalog in bounded batches.
    rows = past(db,begin)
    seq = sequence(rows,np.searchsorted(rows["customer_id"],shoppers,side="right"),shoppers,anchors)
    products = model.item(model.embed(torch.arange(1,len(cat)+1)))
    neural = np.empty((len(seq),80),"i4")
    intent = np.empty_like(neural)
    categories = torch.tensor(cat,dtype=torch.long)
    supply = torch.tensor(prob*(1+trends[:,None]/(1+pop[:,None])),dtype=torch.float32)
    for j in range(0,len(seq),64):
        sl = slice(j,j+64)
        query = model.context(torch.as_tensor(seq[sl],dtype=torch.long)).mean(1)
        sim = query@products.T
        relevance = torch.tensor(taste[sl],dtype=torch.float32)@supply.T
        relevance *= torch.tensor(mission[sl],dtype=torch.float32)[:,categories]
        for score,out in [(sim,neural),(relevance,intent)]:
            score[np.arange(len(query)),anchors[sl]] = -torch.inf
            out[sl] = score.topk(80).indices.numpy()
    return neural,intent


SESSION = ["mission","mission_price","prefix_views","search","prefix_price_gap","viewed_before_add"]
def snapshot(db,window,catalog,model=None):
    width = WIDTH+160 if model is not None else WIDTH
    name,begin,end,limit = window
    cat,dept,price,asin,_ = catalog
    size = len(cat)
    # Use a day of embargo to exclude pending cancellations and boundary sessions.
    history = db.execute("""SELECT customer_id,sku,order_id,
        date_diff('day',ordered_at,CAST(? AS TIMESTAMP))::INT AS age
        FROM purchases JOIN inventory USING(asin)
        WHERE ordered_at < CAST(? AS TIMESTAMP)-INTERVAL 1 DAY ORDER BY order_id,sku""",[begin,begin]).fetchnumpy()
    e = db.execute("""SELECT customer_id,sku,countif(event='view')::INT v,
        countif(event='add')::INT a,countif(event='remove')::INT r,
        date_diff('day',max(event_at),CAST(? AS TIMESTAMP))::INT AS age_days
        FROM events JOIN inventory USING(asin)
        WHERE event_at < CAST(? AS TIMESTAMP)-INTERVAL 1 DAY
        GROUP BY customer_id,sku ORDER BY customer_id,sku""",[begin,begin]).fetchnumpy()
    u,i,orders = (history[k] for k in ("customer_id","sku","order_id"))
    # Build all collaborative representations before reading any target-window baskets.
    def sparse(values,rows,cols,shape=(100001,size)):
        return csr_matrix((values.astype("f"),(rows,cols)),shape=shape)
    bought = sparse(np.ones(len(i)),u,i)
    views,adds,removes,days = [sparse(e[k],e["customer_id"],e["sku"]) for k in ("v","a","r","age_days")]
    del e
    interaction = bought + .1*views + .5*(adds-removes)
    pop = np.bincount(i,minlength=size)
    baskets = sparse(np.ones(len(i)),orders,i,(int(orders.max())+1,size))
    # Suppress the diagonal to avoid recommending an anchor back to the shopper.
    pairs = (baskets.T@baskets).tocsr()
    pairs.setdiag(0)
    pairs.eliminate_zeros()
    pairs.sort_indices()
    co = normalize(pairs,norm="l1")
    category_baskets = sparse(np.ones(len(i)),orders,cat[i],(baskets.shape[0],cat.max()+1))
    category_baskets.data[:] = 1
    cc = (category_baskets.T@category_baskets).toarray()
    confidence = cc/np.maximum(1,cc.diagonal()[:,None])
    # Conditional popularity of candidate SKUs given the anchor category.
    category_items = category_baskets.T @ baskets
    category_items = category_items.tocsr()
    # Soft customer price groups estimated from purchases alone, within category.
    residual = np.log(price)-((np.bincount(cat[i],weights=np.log(price[i]),minlength=cat.max()+1)
                              /np.maximum(1,np.bincount(cat[i],minlength=cat.max()+1)))[cat])
    mean = (bought@residual)/(1+np.asarray(bought.sum(axis=1)).ravel())
    membership = softmax(-7*(mean[:,None]-[-.5,0,.5])**2,axis=1)
    for _ in range(10):
        freq = bought.T@membership+.15
        totals = np.stack([np.bincount(cat,weights=z) for z in freq.T],axis=1)
        prob = freq/totals[cat]
        logits = bought@np.log(prob)+np.log(membership.mean(axis=0))
        membership = softmax(logits,axis=1)
    recent = history["age"]<=61
    rb = sparse(recent,orders,i,baskets.shape)
    rb.eliminate_zeros()
    recent_pairs = (rb.T@rb).tocsr()
    recent_pairs.setdiag(0)
    recent_pairs.eliminate_zeros()
    trends = np.bincount(i[recent],minlength=size)
    print(name,"history ready",flush=True)
    del baskets,category_baskets
    attrs = db.execute("SELECT brand,color,rating FROM inventory ORDER BY sku").df()
    brand,color = [pd.factorize(attrs[k])[0]+1 for k in ("brand","color")]
    rating = attrs.rating.fillna(0).to_numpy()
    def breakdown(keys):
        return sparse(np.ones(len(i)),u,keys[i],(100001,int(keys.max())+1))
    departments,brands,colors = map(breakdown,(dept,brand,color))
    total = np.bincount(u,minlength=100001)
    pools = {d:top(ix:=np.flatnonzero(dept==d),pop[ix],WIDTH+1) for d in np.unique(dept)}
    popular = top(np.arange(size),pop,WIDTH+1)
    # Pick the evaluation sample without filtering on shopper history or retrieval success.
    sample = db.execute("""SELECT order_id,customer_id,list(sku ORDER BY hash(sku,order_id,42)) AS basket
        FROM purchases JOIN inventory USING(asin) WHERE ordered_at>=? AND ordered_at<?
        GROUP BY order_id,customer_id HAVING count(*)>1 ORDER BY hash(order_id,42) LIMIT ? OFFSET ?""",
        [begin,end,limit,18000 if name=="unseen" else 0]).fetchall()
    shoppers = np.array([row[1] for row in sample])
    anchors = np.array([row[2][0] for row in sample])
    if model is not None:
        viewed,searches = prefix(db,sample,anchors)
    truth = [[v for v in row[2] if v!=a] for a,row in zip(anchors,sample)]
    assert len(sample)==limit and np.intersect1d(orders,[r[0] for r in sample]).size==0
    ids = np.empty((limit,width),"i4")
    def row(matrix,j):
        sl = slice(matrix.indptr[j],matrix.indptr[j+1])
        return matrix.indices[sl],matrix.data[sl]
    weights = softmax(logits[shoppers]+np.log(prob[anchors]),axis=1)
    if model is not None:
        # Estimate the distribution of other basket categories, allowing same-category pairs.
        cats = sparse(np.ones(len(i)),orders,cat[i],(int(orders.max())+1,int(cat.max())+1))
        other = (cats.T@cats).toarray()
        other[np.diag_indices_from(other)] -= np.bincount(cat[i],minlength=len(other))
        past_mix = breakdown(cat)[shoppers].toarray()
        mission = normalize(other[cat[anchors]]*(1+np.log1p(past_mix)),norm="l1")
        valid = viewed>=0
        taste = softmax(logits[shoppers]+(np.log(prob[viewed])*valid[:,:,None]).sum(1),axis=1)
        neural,intent = retrieve(db,begin,model,anchors,shoppers,mission,cat,taste,prob,trends,pop)
    tier_pool = {}
    for c in np.unique(cat):
        keys,counts = row(category_items,c)
        for group in range(3):
            strength = freq[keys,group]/freq[keys].sum(axis=1)
            tier_pool[c,group] = top(keys,counts*strength*(1+trends[keys]/(pop[keys]+1)),WIDTH+1)
    for t,(buyer,a) in enumerate(zip(shoppers,anchors)):
        px,pv = row(pairs,a)
        hx,hv = row(interaction,buyer)
        # Reserve space for customer history and item-item neighbours before backfill.
        rx,rv = row(recent_pairs,a)
        options = [*top(hx,hv,75),*top(rx,rv,36),*top(px,pv,32),
                   *top(px,pv/np.sqrt(1+pop[px]),20),
                   *tier_pool[cat[a],weights[t].argmax()]]
        options.extend(pools[dept[a]])
        options.extend(popular)
        primary = [s for s in dict.fromkeys(options) if s!=a]
        combined = primary[:WIDTH]
        if model is not None:
            combined.extend([*neural[t],*intent[t],*primary[WIDTH:]])
        unique = list(dict.fromkeys(combined))
        if len(unique)<width:
            taken = set(unique+[a])
            unique.extend(k for k in range(width+1) if k not in taken)
        ids[t] = unique[:width]
    assert not (ids==anchors[:,None]).any() and (np.diff(np.sort(ids,axis=1))>0).all()
    def get(m,rows,cols):
        return np.asarray(m[rows.repeat(width),cols.ravel()]).reshape(ids.shape)
    def similarity(source,dest):
        out = np.empty(ids.shape,"f")
        for start in range(0,len(ids),256):
            sl = slice(start,start+256)
            out[sl] = np.einsum("ij,ikj->ik",source[sl],dest[ids[sl]])
        return out
    fields = FEATURES+EXTRA+(SESSION if model is not None else [])
    x = np.empty((*ids.shape,len(fields)),"f")
    a = anchors[:,None]
    def put(key,values):
        x[:,:,fields.index(key)] = values
    put("popularity",np.log1p(pop[ids]))
    put("same_department",dept[a]==dept[ids])
    put("same_category",cat[a]==cat[ids])
    put("price_distance",abs(np.log(price[ids]/price[a])))
    n = get(pairs,anchors,ids)
    put("basket_pairs",n)
    put("item_cosine",n/np.sqrt((1+pop[a])*(1+pop[ids])))
    put("category_confidence",confidence[cat[a],cat[ids]])
    times = get(bought,shoppers,ids)
    put("purchases",times)
    put("adds",get(adds,shoppers,ids))
    put("views",get(views,shoppers,ids))
    put("removed",get(removes,shoppers,ids))
    days = get(days,shoppers,ids)
    put("recency",np.where(days>0,1/(1+days),0))
    put("anchor_repeats",np.asarray(bought[shoppers,anchors]).reshape(-1,1))
    put("department_share",get(departments,shoppers,dept[ids])/(1+total[shoppers,None]))
    put("also_bought_together",get(co,anchors,ids))
    put("personal_frequency",times/(1+total[shoppers,None]))
    recent_n = get(recent_pairs,anchors,ids)
    put("recent_pairs",recent_n)
    put("recent_lift",recent_n/(1+trends[ids]))
    put("growth",trends[ids]/(1+pop[ids]))
    put("recent_pop",trends[ids])
    put("category_item_count",get(category_items,cat[anchors],ids))
    put("anchor_pop",pop[a])
    put("conditional_pop",similarity(weights,prob)*confidence[cat[a],cat[ids]])
    put("tier_share",similarity(weights,freq/freq.sum(axis=1,keepdims=True)))
    put("relative_price_gap",abs(residual[ids]-mean[shoppers,None]))
    put("user_interest",get(interaction,shoppers,ids))
    put("anchor_interest",np.asarray(interaction[shoppers,anchors]).reshape(-1,1))
    put("category_clicks",get(breakdown(cat),shoppers,cat[ids]))
    put("pair_share",n/(pop[ids]+1))
    for key,attr,table in [("brand",brand,brands),("color",color,colors)]:
        known = attr[ids]>0
        put("same_"+key,known&(attr[ids]==attr[a]))
        put(key+"_history",known*get(table,shoppers,attr[ids]))
    put("rating",rating[ids])
    if model is not None:
        mass = mission[np.arange(limit)[:,None],cat[ids]]
        put("mission",mass)
        put("mission_price",mass*similarity(taste,prob))
        put("prefix_views",valid.sum(1)[:,None])
        put("search",searches[:,None])
        avg = (residual[viewed]*valid).sum(1)/valid.sum(1)
        put("prefix_price_gap",abs(avg[:,None]-residual[ids]))
        put("viewed_before_add",(ids[:,:,None]==viewed[:,None,:]).any(2))
    assert np.isfinite(x).all()
    y = np.zeros(ids.shape,dtype="i1")
    repeats = []
    for j,actual in enumerate(truth):
        y[j] = np.isin(ids[j],actual)
        past,_ = row(bought,shoppers[j])
        repeats.append(np.isin(actual,past).sum())
    print(name,limit,"queries ready",flush=True)
    diagnostics = {}
    if model is not None:
        targets = np.array([v+[-1]*(4-len(v)) for v in truth])
        diagnostics = dict(neural_hits=(neural[:,:,None]==targets[:,None,:]).any(1).sum(1),
                           mission_hits=(intent[:,:,None]==targets[:,None,:]).any(1).sum(1),
                           prior_support=np.where(targets>=0,pop[targets],-1))
    return dict(**diagnostics,x=x,y=y,n=np.array(list(map(len,truth))),ids=ids,shoppers=shoppers,
                orders=np.array([r[0] for r in sample]),anchors=anchors,repeats=np.array(repeats),
                actual=np.array([v+[-1]*(4-len(v)) for v in truth]))


def diversify(scores, ids, category, penalty, novelty=0, popularity=None):
    """Greedy top ten, with diminishing utility for near-duplicate categories."""
    if penalty==0 and novelty==0:
        return scores
    remaining = scores.copy()
    out = np.zeros_like(scores)
    cats = category[ids]
    row = np.arange(len(scores))
    for k in range(10):
        # Preserve the first five recommendations. Reduce head-item dominance
        # lower in the list, using only popularity estimated before the cutoff.
        if k==5 and novelty:
            remaining -= novelty*popularity
        best = remaining.argmax(axis=1)
        out[row,best] = 10-k
        remaining[row,best] = -np.inf
        remaining -= penalty*(cats==cats[row,best,None])
    return out


def evaluate(data,scores,catalog):
    values = metrics(data,scores,catalog)
    values["candidate_recall"] = float((data["y"].sum(axis=1)/data["n"]).mean())
    # At most n relevant ASINs per basket, and at most ten exposures per query.
    ceilings = dict.fromkeys(values,1.)
    ceilings["precision"] = float(data["n"].mean()/10)
    ceilings["catalog_coverage"] = min(1.,10*len(data["ids"])/len(catalog[0]))
    fraction = {k:values[k]/ceilings[k] for k in values}
    return {"at_10":values,"maxima":ceilings,"fraction":fraction,
            "met":[k for k,v in fraction.items() if v>=.6]}


def discovery(data, scores):
    hits, _ = ranking(data,scores)
    seen = data["x"][:,:,FEATURES.index("purchases")]>0
    idx = np.argsort(-scores,axis=1,kind="stable")[:,:10]
    repeated = (hits*np.take_along_axis(seen,idx,axis=1)).sum()
    n = data["repeats"].sum()
    return {"repeat_recall":float(repeated/max(1,n)),
            "discovery_recall":float((hits.sum()-repeated)/max(1,data["n"].sum()-n))}


# Phase 7.4. Both towers share a product encoder. SASRec sees up to 12 prior
# purchases followed by the known basket anchor. Index zero is left padding.
PREVIOUS = EXPERIMENTS / "neural_retrieval"
OUT = EXPERIMENTS / "session_experts"
NEURAL = ["tower", "sasrec", "last_pair", "history_affinity", "category_repeat"]


class ShoppingNet(nn.Module):
    def __init__(self, catalog):
        super().__init__()
        cat, dept, price = catalog[:3]
        self.register_buffer("cat",torch.tensor(np.r_[0,cat+1],dtype=torch.long))
        self.register_buffer("dept",torch.tensor(np.r_[0,dept+1],dtype=torch.long))
        self.register_buffer("cost",torch.tensor(np.r_[0,np.log(price)-np.log(price).mean()],dtype=torch.float32))
        self.sku = nn.Embedding(len(cat)+1,8,padding_idx=0,sparse=True)
        self.category = nn.Embedding(int(cat.max())+2,8,padding_idx=0)
        self.department = nn.Embedding(int(dept.max())+2,4,padding_idx=0)
        self.product = nn.Linear(21,16)
        self.item = nn.Sequential(nn.Linear(16,16),nn.LayerNorm(16))
        self.query = nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,16),nn.LayerNorm(16))
        self.position = nn.Embedding(13,16)
        self.block = nn.TransformerEncoderLayer(16,2,32,.1,batch_first=True,norm_first=True)
        self.seq = nn.Sequential(nn.Linear(16,16),nn.LayerNorm(16))

    def embed(self,i):
        return self.product(torch.cat([self.sku(i),self.category(self.cat[i]),
                                       self.department(self.dept[i]),self.cost[i].unsqueeze(-1)],-1))

    def context(self,history):
        h = self.embed(history)
        valid = history.ne(0)
        avg = (h[:,:-1]*valid[:,:-1,None]).sum(1)/valid[:,:-1].sum(1,keepdim=True).clamp_min(1)
        query = self.query(torch.cat([avg,h[:,-1]],1))
        pos = torch.arange(h.size(1))
        # Padding queries attend only themselves. Real queries never read padding.
        mask = (pos[None,:]>pos[:,None]) | (~valid[:,None,:] & (pos[None,:]!=pos[:,None]))
        sequence = self.block(h+self.position(pos),src_mask=mask.repeat_interleave(2,0))
        return torch.stack([query,self.seq(sequence[:,-1])],1)


def past(db,begin):
    return db.execute("""SELECT customer_id,sku,order_id FROM purchases JOIN inventory USING(asin)
        WHERE ordered_at < CAST(? AS TIMESTAMP)-INTERVAL 1 DAY
        ORDER BY customer_id,ordered_at,order_id,hash(sku,order_id,74)""",[begin]).fetchnumpy()


def sequence(rows,ends,buyers,anchors):
    idx = ends[:,None]+np.arange(-12,0)
    valid = (idx>=0)&(rows["customer_id"][idx]==buyers[:,None])
    return np.column_stack([np.where(valid,rows["sku"][idx]+1,0),anchors+1])


@torch.no_grad()
def augment(db,window,catalog,model,data):
    rows = past(db,window[1])
    u,i,o = (rows[k] for k in ("customer_id","sku","order_id"))
    assert not np.intersect1d(o,data["orders"]).size
    buyers,ids = data["shoppers"],data["ids"]
    history = sequence(rows,np.searchsorted(u,buyers,side="right"),buyers,data["anchors"])
    cat = catalog[0]
    baskets = csr_matrix((np.ones(len(i),"f"),(o,i)),shape=(int(o.max())+1,len(cat)))
    graph = (baskets.T@baskets).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph = normalize(graph,norm="l1")
    graph.resize((len(cat)+1,len(cat)))
    output = np.empty((*ids.shape,len(NEURAL)),"f")
    item = model.item(model.embed(torch.arange(len(cat)+1)))
    for j in range(0,len(ids),128):
        sl = slice(j,j+128)
        seq = history[sl]
        q = model.context(torch.as_tensor(seq,dtype=torch.long))
        keys = ids[sl]
        output[sl,:,:2] = (item[keys+1]@q.transpose(1,2)/4).numpy()
        prev = seq[:,:-1]-1
        edges = graph[prev.ravel().repeat(ids.shape[1]),np.repeat(keys,12,axis=0).ravel()]
        edges = np.asarray(edges).reshape(len(keys),12,ids.shape[1])
        output[sl,:,2] = edges[:,-1]
        output[sl,:,3] = edges.sum(1)
        output[sl,:,4] = ((cat[prev][:,:,None]==cat[keys][:,None,:])&(prev[:,:,None]>=0)).sum(1)
    assert np.isfinite(output).all()
    data["x"] = np.concatenate([data["x"],output],axis=2)
    print(window[0],"neural and graph signals ready",flush=True)


def experts(data):
    fields = FEATURES+EXTRA+SESSION+NEURAL
    x,y = data["x"],data["y"]
    seen = x[:,:,fields.index("purchases")]>0
    # Retain strong alternatives plus a uniform background. Inverse sampling
    # weights put the two specialists on the same probability scale.
    hard = (x[:,:,8]>0)|(x[:,:,9]>0)
    for feature in ["conditional_pop","tower","sasrec","history_affinity"]:
        score = x[:,:,fields.index(feature)]
        hard |= (score>np.partition(score,-18,axis=1)[:,[-18]])
    certain = hard | (y>0) | seen
    keep = certain | (np.random.default_rng(74).random(y.shape)<.1)
    models = []
    for name,mask in [("repeat",seen),("discovery",~seen)]:
        use = mask & keep
        dataset = lgb.Dataset(x[use],label=y[use],weight=np.where(certain[use],1.,10.),
                              feature_name=fields)
        model = lgb.train(dict(objective="binary",learning_rate=.075,num_leaves=15,
                               min_data_in_leaf=50 if name=="repeat" else 160,max_bin=127,
                               seed=74,verbosity=-1,num_threads=3,force_col_wise=True,
                               deterministic=True),dataset,num_boost_round=100)
        model.save_model(str(OUT/f"{name}.txt"))
        models.append(model)
        print(name,"trained",int(use.sum()),flush=True)
    return models


def predict(data,models):
    x = data["x"]
    seen = x[:,:,7]>0
    raw = np.empty(seen.shape)
    for model,mask in zip(models,[seen,~seen]):
        raw[mask] = model.predict(x[mask],raw_score=True,num_threads=3)
    return raw


def baseline_scores(data):
    cfg = json.loads((NEW/"settings.json").read_text())["validation"]
    model = lgb.Booster(model_file=str(NEW/f"model{cfg['index']}.txt"))
    width = model.num_feature()
    assert model.feature_name()==FEATURES+EXTRA
    return model.predict(data["x"][:,:,:width].reshape(-1,width),raw_score=True,
                         num_threads=3).reshape(data["y"].shape),cfg


def rerank(data,raw,catalog,cfg):
    return diversify(raw,data["ids"],catalog[0],cfg["penalty"],cfg["novelty"],data["x"][:,:,0])


def load_experts(folder):
    return [lgb.Booster(model_file=str(folder/f"{name}.txt")) for name in ("repeat","discovery")]


def previous(data):
    # Phase 7.4 sees neither the session features nor the expanded candidate channels.
    x = data["x"]
    n = len(FEATURES+EXTRA)
    if x.shape[2]>n+len(NEURAL):
        x = np.concatenate([x[:,:,:n],x[:,:,-len(NEURAL):]],axis=2)
    cfg = json.loads((PREVIOUS/"settings.json").read_text())["validation"]
    base,_ = baseline_scores(data)
    return (1-cfg["blend"])*predict({"x":x},load_experts(PREVIOUS))+cfg["blend"]*base,cfg


def shortlist(data):
    return {k:(v[:,:WIDTH] if k in ("x","ids","y") else v) for k,v in data.items()}


def tune(data,models,catalog):
    old,cfg = previous(data)
    raw = predict(data,models)
    trials = []
    for blend in (0.,.4,.8):
        mixed = blend*old+(1-blend)*raw
        for penalty,novelty in [(0,0),(.25,.1),(.5,.3),(.8,.65),(1.,1.)]:
            setting = dict(blend=blend,penalty=penalty,novelty=novelty)
            scores = rerank(data,mixed,catalog,setting)
            trials.append(dict(**setting,**evaluate(data,scores,catalog),**discovery(data,scores)))
    floor = .98*max(t["at_10"]["ndcg"] for t in trials)
    eligible = [t for t in trials if t["at_10"]["ndcg"]>=floor]
    minimum = .95*max(t["discovery_recall"] for t in eligible)
    best = max((r for r in eligible if r["discovery_recall"]>=minimum),
               key=lambda r:sum(min(.6,v) for v in r["fraction"].values())+3*r["discovery_recall"])
    control = shortlist(data)
    report = dict(validation=best,validation_control=evaluate(control,rerank(control,old[:,:WIDTH],catalog,cfg),catalog))
    (OUT/"settings.json").write_text(json.dumps(report,indent=2))
    print("Locked",best,flush=True)
    return report


def analyze(data,items):
    # These outcome-based groups are for diagnosis only, after scoring.
    targets = data["actual"]
    support = data["prior_support"]
    matches = data["ids"][:,:,None]==targets[:,None,:]
    retrieved = matches.any(1)
    hit = (items[:,:,None]==targets[:,None,:]).any(1)
    repeat = (matches & (data["x"][:,:,7,None]>0)).any(1)
    assert repeat.sum()<=data["repeats"].sum()
    strata = {}
    for name,mask in [("no_previous_sales",support==0),("one_to_ten_sales",(support>0)&(support<=10)),
                      ("over_ten_sales",support>10)]:
        strata[name] = dict(targets=int(mask.sum()),retrieved=int(retrieved[mask].sum()),hits=int(hit[mask].sum()))
    new_items = int(data["n"].sum()-data["repeats"].sum())
    return dict(discovery_ceiling=float((retrieved.sum()-repeat.sum())/max(1,new_items)),
                sales_history=strata,targets=int(data["n"].sum()),repeat_targets=int(data["repeats"].sum()),
                missed_in_retrieval=int(((targets>=0)&~retrieved).sum()),
                missed_in_ranking=int((retrieved&~hit).sum()),hits=int(hit.sum()),
                neural_recall_80=float((data["neural_hits"]/data["n"]).mean()),
                mission_recall_80=float((data["mission_hits"]/data["n"]).mean()),
                oracle_within_candidates=float((data["y"].sum(1)/data["n"]).mean()))


def compare(random,data,models,catalog,report):
    np.testing.assert_array_equal(random["orders"],data["orders"])
    for folder in (DEST,NEW,PREVIOUS):
        prior = pd.read_parquet(folder/"predictions.parquet",columns=["order_id"])
        assert not np.intersect1d(prior.order_id,data["orders"]).size
    old,cfg = previous(data)
    control = shortlist(data)
    baseline = rerank(control,old[:,:WIDTH],catalog,cfg)
    chosen = report["validation"]
    raw = (1-chosen["blend"])*predict(data,models)+chosen["blend"]*old
    revised = rerank(data,raw,catalog,chosen)
    original = rerank(random,previous(random)[0],catalog,cfg)
    results = {}
    sku = catalog[3]
    frame = dict(order_id=data["orders"],customer_id=data["shoppers"],anchor=sku[data["anchors"]],
                 actual=[sku[t[t>=0]].tolist() for t in data["actual"]])
    for label,d,scores in [("random_anchor_74",random,original),("first_add_74",control,baseline),
                           ("first_add_75",data,revised)]:
        results[label] = {**evaluate(d,scores,catalog),**discovery(d,scores)}
        hits,items = ranking(d,scores)
        if d is random:
            continue
        frame[label] = list(sku[items])
        discount = 1/np.log2(np.arange(10)+2)
        ndcg = (hits@discount)/discount.cumsum()[d["n"]-1]
        if d is control:
            reference = ndcg
    delta = ndcg-reference
    _,cluster = np.unique(data["shoppers"],return_inverse=True)
    se = np.linalg.norm(np.bincount(cluster,weights=delta-delta.mean()))/len(delta)
    report.update(results=results,ndcg_delta_95pct=[delta.mean()-1.96*se,delta.mean()+1.96*se],
                  test_baskets=len(delta),predictability=analyze(data,items))
    pd.DataFrame(frame).to_parquet(OUT/"predictions.parquet",index=False)
    report["mean_abs_shap"] = {}
    for model,name,mask in zip(models,["repeat","discovery"],[data["x"][:,:,7]>0,data["x"][:,:,7]==0]):
        row,col = np.nonzero(mask)
        ix = np.random.default_rng(75).choice(len(row),min(2000,len(row)),replace=False)
        sample = data["x"][row[ix],col[ix]]
        values = model.predict(sample,pred_contrib=True,num_threads=3)
        np.testing.assert_allclose(values.sum(axis=1),model.predict(sample,raw_score=True,num_threads=3),atol=1e-5)
        report["mean_abs_shap"][name] = dict(zip(model.feature_name(),abs(values[:,:-1]).mean(axis=0).tolist()))
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report["predictability"],flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT/"metrics.json").exists():
        raise SystemExit("Holdout scored. See data/experiments/session_experts/metrics.json.")
    torch.set_num_threads(3)
    with connect(DATA/"behavior") as db:
        db.execute("SET enable_progress_bar=false")
        catalog = inventory(db)
        model = ShoppingNet(catalog)
        model.load_state_dict(torch.load(PREVIOUS/"towers.pt",weights_only=True))
        model.eval()
        for window in WINDOWS[:2]+[("unseen",*WINDOWS[2][1:])]:
            data = snapshot(db,window,catalog,model)
            augment(db,window,catalog,model,data)
            if window[0]=="train":
                models = experts(data)
            elif window[0]=="validation":
                report = tune(data,models,catalog)
            else:
                random = snapshot(db,window,catalog)
                augment(db,window,catalog,model,random)
                compare(random,data,models,catalog,report)
            del data
            gc.collect()


if __name__=="__main__":
    run()
