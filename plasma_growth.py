"""Estimate ante-to-ante joker growth from completed Plasma training games and price public upgrades."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import sys
from pathlib import Path
import numpy as np
from az_campaign import ROOT,az,read,sig,write
from blue_lineup_trade import NEVER,Trader,capacity
from native_market_preview import front
from native_visible import E,J
from shop_loss_risk import corpus
from sim_public_view import signed_exp

FIT=ROOT/"runs/achievement-training/plasma-ante-growth/fit.json"


def fit():
    if FIT.exists():return
    FIT.parent.mkdir(parents=True,exist_ok=True)
    pools=[defaultdict(list),defaultdict(list)];cash=[[],[]];seen=set()
    sources=corpus("purple")
    for f in sources:
        for r in read(f):
            seed=r["seed"]
            if seed in seen:continue
            seen.add(seed);fold=int(hashlib.sha256(("plasma-growth/"+seed).encode()).hexdigest()[:8],16)%5==0
            g=az.Game(seed,"b_plasma",6,False);previous={};old=0;wallet=None
            for move in r["tape"]:
                if move=="end_shop" and g.ante!=old:
                    o=g.encode(0,False,False,False);ids=o["tok_i"][:int(o["n_tokens"])];tf=o["tok_f"][:len(ids)]
                    owned={};twins=Counter(int(z[1]) for z in ids if z[0]==2)
                    for row,z in zip(ids,tf):
                        key=int(row[1])
                        if row[0]==2 and 2<=key<152 and twins[key]==1:
                            owned[J[key-2]]=np.array([signed_exp(float(z[j])) for j in (4,5,6)])
                    money=float(o["glob_f"][7])*25
                    if old+1==g.ante and wallet is not None:
                        cash[fold].append(money-wallet)
                        for k in owned.keys()&previous.keys():
                            pools[fold][k].append(owned[k]-previous[k])
                    old,previous,wallet=g.ante,owned,money
                g.step(move)
            assert g.is_terminal() and g.run_won==bool(r["win"]) and g.chips==r["proof"]["score"]
    rates={};coverage={}
    for k,items in sorted(pools[0].items()):
        test=pools[1][k]
        if len(items)<8 or len(test)<3:continue
        train=np.asarray(items);test=np.asarray(test)
        # Large losses caused by selling and reacquiring the same joker are not growth.
        cap=np.quantile(np.abs(train),.95,axis=0)
        beta=np.clip(train,-cap,cap).sum(axis=0)/(len(train)+12)
        accepted=(np.mean((test-beta)**2,axis=0)<np.mean(test**2,axis=0))&(np.abs(beta)>.015)
        beta=np.where(accepted,beta,0.)
        if np.any(beta):
            rates[k]=beta.tolist();coverage[k]=[len(train),len(test)]
    assert len(seen)>=300 and len(rates)>=5
    write(FIT,dict(source=sig(__file__),sources={f.relative_to(ROOT).as_posix():sig(f) for f in sources},
                   training_seeds=sorted(seen),rates=rates,coverage=coverage,cash=float(np.clip(np.median(cash[0]),0,15))))
    print("Frozen Plasma growth estimates",len(seen),len(rates),flush=True)


@lru_cache(None)
def weights(digest):
    assert sig(FIT)==digest
    data=read(FIT)
    assert data["source"]==sig(__file__)
    return data


def validate(p):
    cfg=p["plasma_growth"]
    assert p["stake"]==6 and cfg["source"]==sig(__file__) and cfg["capacity"]==sig(ROOT/".runtime/balatro_market_preview.pyd")
    return weights(cfg["fit"])


class Growth(Trader):
    def __init__(self,p):
        m=validate(p)
        self.rates,self.growth_cash=m["rates"],m["cash"]
        self.horizon,self.weight,self.minimum=p["plasma_growth"]["rule"]
        self.start=1;self.back="b_plasma";self.stake=6
        self.opening=None;self.used={};self.pending={};self.stats=Counter()

    def project(self,line,n):
        projected=[]
        for item in line:
            out=dict(item)
            for field,start,rate in zip(("mult","x_mult","bonus"),(0.,1.,0.),self.rates.get(item["key"],(0.,0.,0.))):
                if rate:
                    out[field]=max(0.,(out.get(field) if out.get(field) is not None else start)+n*rate)
            projected.append(out)
        return projected

    def choose(self,v,i,action,legal):
        stamp=v["ante"],v["round"];line=list(v.get("jokers") or []);stock=list(v.get("shop") or [])
        pending=self.pending.pop(i,None)
        if pending:
            when,slot,key,ed,remaining=pending
            if stamp==when and tuple((it["key"],it.get("edition")) for it in line)==remaining and slot<len(stock):
                if (stock[slot]["key"],stock[slot].get("edition"))==(key,ed) and f"buy {slot}" in legal:
                    self.stats["filled_after_sale"]+=1
                    return f"buy {slot}"
        if (action not in ("end_shop","reroll") or self.used.get(i)==stamp or v["ante"]>=8 or not v.get("deck_catalog")
                or not v.get("blinds") or v["blinds"][2]["key"]=="bl_amber_acorn"
                or any(j.get("hidden") for j in line)):return action
        offers=[(s,it) for s,it in enumerate(stock) if it.get("key") in self.rates or it.get("key") in {"j_bull","j_bootstraps"}]
        if not offers:return action
        pool=[]
        for card in v["deck_catalog"]:
            if card.get("key") not in E:return action
            pool.extend([front(card)]*card["n"])
        if not pool or len(pool)!=v["total_n"]:return action
        pool.sort();money=v["money"];n=min(self.horizon,8-v["ante"])
        future=dict(v,ante=v["ante"]+n)
        def project_score(cards,cash):
            now=capacity(v,cards,pool,cash)
            later=capacity(future,self.project(cards,n),pool,cash+n*self.growth_cash)
            return None if now is None or later is None else (now,later)
        ref=project_score(line,money)
        if ref is None:return action
        best=self.minimum;choice=None
        for slot,it in offers:
            item=dict(key=it["key"],edition=it.get("edition"),eternal=bool(it.get("eternal")),rental=bool(it.get("rental")),
                      sell_cost=max(1,it["cost"]//2))
            if f"buy {slot}" in legal:slots=[None]
            elif len(line)>=v["joker_limit"] and item["edition"]!="negative":
                slots=[j for j,old in enumerate(line) if f"sell_joker {j}" in legal and not old.get("eternal")
                       and old["key"] not in NEVER and old.get("edition")!="negative"]
            else:continue
            for j in slots:
                net=it["cost"]-(line[j].get("sell_cost",0) if j is not None else 0)
                if money-net<v.get("bank",0):continue
                rest=[x for a,x in enumerate(line) if a!=j]
                score=project_score(rest+[item],money-net)
                if score is None or score[0]<ref[0]-.30:continue
                gain=(1-self.weight)*(score[0]-ref[0])+self.weight*(score[1]-ref[1])
                gain-=.012*max(0,net)+.025*(j is not None)+.06*bool(it.get("rental"))
                if gain>best:
                    best=gain;choice=(slot,j,it,tuple((x["key"],x.get("edition")) for x in rest))
        if not choice:return action
        slot,j,it,remaining=choice;self.used[i]=stamp
        if j is None:
            self.stats["growth_buys"]+=1
            return f"buy {slot}"
        self.stats["growth_exchanges"]+=1
        self.pending[i]=(stamp,slot,it["key"],it.get("edition"),remaining)
        return f"sell_joker {j}"


if __name__=="__main__":fit()
