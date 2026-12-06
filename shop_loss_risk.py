"""Fit near-term loss risk from complete training tapes and test a budget for threatened shops."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__" and sys.argv[1:2] == ["purple"]:
    sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from az_campaign import az, read, seeds, sig, write
from copy_blue_select import paired
from copy_session import OUT
from ladder_store import encode, sha
from native_visible import CENTER
from gold_route import games as gold_games
from ladder_finetune import deploy

GOLD = ROOT / "runs/gold-collection"
PROTECT = {CENTER["j_"+x] for x in ("blueprint","brainstorm","mr_bones")}
KNOBS = [
    (.18,5,4,.14), (.27,7,4,.20), (.38,8,3,.22),
    (.18,13,3,.22), (.28,14,2,.32), (.40,17,2,.38),
]
PUBLIC_FIELDS = ("glob_f","glob_i","tok_i","tok_f","ops","n_ops","n_tokens")


def features(d):
    f=d["glob_f"];n=int(d["n_tokens"]);ids=d["tok_i"][:n];v=d["tok_f"][:n]
    held=ids[:,0]==2;levels=v[ids[:,0]==10,0]
    ante=float(f[0]);cash=np.arcsinh(25*float(f[7])/20)
    caps=np.clip(f[155:161],-4,4).astype(float)
    next_log,boss_log=caps[3],caps[0]
    scalar=np.array([1.,ante,ante*ante,cash,float(f[11]),float(f[10]-f[11]),float(f[37]),float(f[38]),
        float(f[13]),float(max(levels,default=0)),float(sum(levels)),sum(v[held,16]),sum(v[held,18]),
        *caps,ante*next_log,ante*boss_log,cash*next_log,cash*boss_log,
        float(ante>=.5),float(ante>=.75),float(f[1]),float(f[17])])
    counts=np.bincount((ids[held,1]-2).clip(0,149),minlength=150)
    return np.r_[scalar,counts]


def corpus(domain):
    if domain=="purple":
        paths=[OUT/"stake-6-adapter-mixture"/("train-"+str(j)+"-incumbent.json") for j in (0,1)]
        paths += [OUT/"stake-6-cross-deck"/("train-"+str(j)+"-parent.json") for j in (0,1)]
        return paths+[OUT/f"stake-6-teacher-shop-{j}/train-3.json" for j in (4,16,32)]
    return [GOLD/"checkered-shop-pairs/train-3.json"]+[GOLD/f"checkered-teacher-shop-{j}/train-3.json" for j in (4,16,32)]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-32,32)))


def regression(x,y):
    scale=np.maximum(.25,x.std(0));scale[0]=1.;scale[-150:]=1.
    z=x/scale;pen=np.full(z.shape[1],8.);pen[0]=.05;pen[-150:]=18.
    beta=np.zeros(z.shape[1])
    for _ in range(14):
        prob=sigmoid(z@beta);w=np.maximum(.0001,prob*(1-prob))
        delta=np.linalg.solve((z.T*w)@z+np.diag(pen), z.T@(y-prob)-pen*beta)
        beta+=delta
        if np.linalg.norm(delta)<1.e-6:break
    return beta/scale


def fit(domain,d,base):
    paths=corpus(domain)
    digest=[sig(f) for f in paths]
    cache=d/"risk-fit.json"
    if cache.exists():
        q=read(cache);assert q["sources"]==digest and q["implementation"]==sig(__file__)
        return q
    seen=set();xs=[];ys=[];held=[]
    for file in paths:
        for row in read(file):
            seed=row["seed"]
            if seed in seen:continue
            seen.add(seed)
            g=az.Game(seed,base.get("back","b_plasma"),base["stake"],False);shops=[]
            for move in row["tape"]:
                if move=="end_shop":
                    obs=g.encode(0,False,True,False)
                    assert obs["glob_i"][0]==2 and obs["glob_f"][33]>.5
                    shops.append(features(obs))
                g.step(move)
            assert g.is_terminal() and g.run_won==bool(row["win"]) and g.chips==row["proof"]["score"]
            held_game=int(hashlib.sha256(seed.encode()).hexdigest()[:8],16)%5==0
            for i,x in enumerate(shops):
                xs.append(x);ys.append(int(not row["win"] and i>=len(shops)-2));held.append(held_game)
        print("Training-tape exits",domain,file.parent.name,len(seen),len(xs),flush=True)
    x,y,held=np.array(xs),np.array(ys),np.array(held)
    assert held.any() and (~held).any() and len(xs)>1000
    test=sigmoid(x[held]@regression(x[~held],y[~held]));actual=y[held];order=np.argsort(test)
    tail=max(1,len(test)//4)
    result=dict(sources=digest,implementation=sig(__file__),training_seeds=sorted(seen),shop_exits=len(y),
        held_exits=len(actual),held_event_rate=float(actual.mean()),held_brier=float(np.mean((actual-test)**2)),
        constant_brier=float(np.mean((actual-y[~held].mean())**2)),
        lowest_quarter_loss=float(actual[order[:tail]].mean()),highest_quarter_loss=float(actual[order[-tail:]].mean()),
        weights=regression(x,y).tolist())
    write(cache,result);return result


class Shopping:
    def __init__(self,p):
        cfg=p["shop_risk"]
        assert cfg["source"]==sig(__file__)
        self.beta=np.array(cfg["weights"]);self.trigger,self.reserve,self.limit,self.margin=cfg["settings"]
        self.pending={};self.spent={};self.stats=Counter()

    def step(self,d,i,choice):
        f=d["glob_f"];ids=d["tok_i"][:int(d["n_tokens"])];vals=d["tok_f"][:len(ids)]
        ops=d["ops"][:int(d["n_ops"])];cash=round(f[7]*25)
        held=np.flatnonzero(ids[:,0]==2)
        stamp=(round(float(f[0])*8),round(float(f[1])*24))
        follow=self.pending.pop(i,None)
        if follow:
            when,slot,key,edition,remain=follow
            if when==stamp and tuple(ids[held,1])==remain:
                for j,row in enumerate(ops):
                    t=int(row[1])
                    if row[0]==8 and row[7]==slot and ids[t,1]==key and ids[t,5]==edition:
                        self.stats["completed_swaps"]+=1
                        return j
        if ops[choice,0] not in (12,13) or f[33]<.5 or cash<5:return choice
        risk=float(sigmoid(features(d)@self.beta))
        if risk<self.trigger:return choice
        self.stats["risky_shop_decisions"]+=1
        offers=np.flatnonzero((ids[:,0]==4)&(ids[:,1]>=2)&(ids[:,1]<152))
        buys={int(r[1]):j for j,r in enumerate(ops) if r[0]==8 and r[3]==0 and r[6]==0}
        sells={int(r[1]):j for j,r in enumerate(ops) if r[0]==6}
        full=len(held)>=round(float(f[10])*5)
        rating=lambda t:-self.beta[-150+int(ids[t,1])-2]
        best=self.margin;item=None;plan=None
        for t in offers:
            if vals[t,29]<.5:continue
            cost=round(float(vals[t,2])*10)
            replacements=[None] if t in buys else [h for h in held if h in sells and ids[h,1] not in PROTECT and ids[h,5]!=4] if full else []
            for h in replacements:
                net=cost-(round(float(vals[h,3])*10) if h is not None else 0)
                if cash-net<round(f[31]*20):continue
                gain=float(vals[t,26])+.65*rating(t)
                if h is not None:
                    gain+=float(vals[h,26])-.65*rating(h)-.12
                gain-=.012*net+.12*float(vals[t,18])
                if gain>best:
                    best=gain
                    if h is None:item=buys[t];plan=None
                    else:
                        item=sells[h];plan=(stamp,int(ids[t,7]),int(ids[t,1]),int(ids[t,5]),tuple(ids[k,1] for k in held if k!=h))
        if item is not None:
            if plan:self.pending[i]=plan
            self.stats["sell_for_upgrade" if plan else "buy_upgrade"]+=1
            return item
        rr=np.flatnonzero(ops[:,0]==12)
        if not len(rr) or ops[choice,0]!=13:return choice
        previous,used=self.spent.get(i,(None,0))
        if previous!=stamp:used=0
        price=round(float(f[14])*5)
        if used>=self.limit or cash-price<self.reserve+5:return choice
        self.spent[i]=stamp,used+1;self.stats["extra_rerolls"]+=1
        return int(rr[0])

    def apply(self,e,active,op,cm,ds,back,stake):
        for i in np.flatnonzero(active&(e.glob_i[:,0]==2)):
            obs={k:getattr(e,k)[i] for k in PUBLIC_FIELDS}
            j=self.step(obs,int(i),int(op[i]))
            if j!=op[i]:op[i],cm[i],ds[i]=j,0,0


class NativeShopping:
    def __init__(self,p):
        self.policy=Shopping(p)

    def fresh(self):
        self.policy.spent.clear();self.policy.pending.clear()

    def act(self,v,action,reason):
        if v["state"]!="SHOP" or action.startswith("move_joker "):return action,reason
        from achievement_native import encode_view
        legal=[a for a in v["legal"] if not a.startswith("move_joker ")]
        obs,maps=encode_view(v,legal)
        match=[j for j,m in enumerate(maps) if action in m.values()]
        if len(match)!=1:return action,reason
        j=self.policy.step(obs,0,match[0])
        if j==match[0]:return action,reason
        new=maps[j].get(0);assert new in legal
        return new,"risk_based_shop"


def evaluate(p,ss,quick=False):
    adviser=Shopping(p)
    if "gold_route" in p:
        from market_assess import regular_games
        return regular_games(p,ss,quick=quick,after_guard=adviser)
    from copy_portfolio import PortfolioActor
    from copy_rescue import Rescue
    from ladder_checked import run
    from ladder_e import Delta
    parent=PortfolioActor if quick else Rescue
    class RiskActor(parent):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            adviser.apply(e,active,op,cm,ds,"b_plasma",p["stake"])
            return op,cm,ds,extra
    model,cfg=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=cfg
    rows,_=run(model,cfg,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],True,
               stake=p["stake"],actor_cls=RiskActor,actor_kw=kw,skip=True)
    return rows,dict(adviser.stats)


def main(domain):
    purple=domain=="purple"
    src=(OUT/"stake-6-backbone-first/candidate12.json" if purple else GOLD/"checkered-route-1/candidate08.json")
    d=OUT/"stake-6-risk-shopping" if purple else GOLD/"checkered-risk-shopping"
    d.mkdir(exist_ok=True);base=read(src);rp=fit(domain,d,base)
    plan=dict(source=sig(__file__),parent=sha(encode(base)),risk=sig(d/"risk-fit.json"),
              settings=[list(k) for k in KNOBS],training_panels=[64,96],validation_rule="more paired wins on both fixed independent full-game development cohorts")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ranking={};contenders=list(range(len(KNOBS)))
    for pass_id,n in enumerate(plan["training_panels"]):
        ss=seeds(f"SHOP-LOSS-RISK-{domain}-TRAIN-{pass_id}",n)
        assert not set(ss).intersection(rp["training_seeds"])
        for j in contenders:
            p=dict(base,shop_risk=dict(source=plan["source"],fit=plan["risk"],settings=list(KNOBS[j]),weights=rp["weights"]))
            cp=d/f"candidate{j+1:02}.json"
            if cp.exists():assert read(cp)==p
            else:write(cp,p)
            f=d/f"train-{pass_id}-{j+1}.json"
            if not f.exists():
                rows,stats=evaluate(p,ss,True);write(f,rows);write(d/f"stats-{pass_id}-{j+1}.json",stats)
            score=sum(r["win"] for r in read(f));ranking[j]=ranking.get(j,0)+score
            print("Shop reserve selection",domain,pass_id,j+1,score,n,flush=True)
        contenders=sorted(contenders,key=lambda j:-ranking[j])[:2]
    best=contenders[0]+1;p=read(d/f"candidate{best:02}.json");out={}
    for label,n in (("A",64 if purple else 80),("B",80 if purple else 96)):
        if purple:
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        else:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "SHOP-LOSS-GOLD-CHECK-B",n)
            ref=GOLD/"checkered-route-1/dev-8.json" if label=="A" else d/"parent-B.json"
            if not ref.exists():
                m,c=deploy(base);write(ref,gold_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        assert not set(ss).intersection(rp["training_seeds"])
        f=d/f"held-{label}.json"
        if not f.exists():
            rows,stats=evaluate(p,ss);write(f,rows);write(d/f"interventions-{label}.json",stats)
        rows=read(f);out[label]=paired(rows,read(ref))
        if not purple:out[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rows)
        write(d/"development.json",out);print("Full paired evaluation",domain,label,out[label],flush=True)
        if out[label]["improved"]<=out[label]["lost"]:break
    b=out.get("B");good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,qualified=good,results=out))


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("domain",choices=["gold","purple"]);main(q.parse_args().domain)
