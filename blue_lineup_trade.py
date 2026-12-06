"""Price a legal visible joker purchase, including a committed sale, as a whole new lineup."""
from collections import Counter
from functools import lru_cache
import math
import sys
import numpy as np
from achievement_decks import inventory,check_gate,stage_path
from achievement_gate import certified
from az_campaign import ROOT,actioncode,read,seeds,sig,write
from blue_build_fit import OUT as FIT
from blue_opening import Opening,anchor,run
from copy_blue_select import paired
from ladder_store import encode,sha
from native_hand_preview import arguments,EDITIONS,SEALS,SUITS
from native_market_preview import build_features,front
from native_visible import CENTER,E,J,R,V
from sim_public_view import round_view,signed_exp

INV={value:key for key,value in CENTER.items()}
NEVER={"j_blueprint","j_brainstorm","j_mr_bones"}
RULES=[(2,.14,.018),(3,.28,.028),(4,.12,.044)]


@lru_cache(None)
def worth(fingerprint):
    assert fingerprint==sig(FIT/"values.json")
    return np.asarray([s["joker"] for s in read(FIT/"values.json")["results"]])


def validate(p):
    c=p["blue_trade"]
    assert c["source"]==sig(__file__) and c["capacity"]==sig(ROOT/".runtime/balatro_market_preview.pyd")
    return worth(c["value"])


def market_view(d,back,stake):
    v=round_view(d,back,stake)
    if not v:return None
    ids=d["tok_i"][:int(d["n_tokens"])];ft=d["tok_f"][:len(ids)];v["blinds"]=[]
    for r in np.flatnonzero(ids[:,0]==9):
        status=next((s for j,s in enumerate(("Select","Upcoming","Current","Defeated","Skipped")) if ft[r,2+j]),"Upcoming")
        v["blinds"].append(dict(key=INV.get(int(ids[r,1]),""),status=status,target=round(math.expm1(float(ft[r,0])))))
    if len(v["blinds"])!=3:return None
    v["used"]=[k for j,k in enumerate(V) if d["glob_f"][48+j]]
    v["shop"]=[]
    for r in np.flatnonzero(ids[:,0]==4):
        key=INV.get(int(ids[r,1]),"")
        v["shop"].append(dict(key=key,cost=round(ft[r,2]*10),edition=EDITIONS[ids[r,5]],eternal=bool(ft[r,15]),rental=bool(ft[r,18])))
    v["bank"]=round(float(d["glob_f"][31])*20);return v


def capacity(v,line,pool,cash):
    boss=v["blinds"][2];initial=v["deck_catalog"][0]
    view=dict(v,hand=[initial],jokers=line,current=boss["key"],blind=boss["target"],chips=0,
              money=cash,disabled=False,draw_n=len(pool)-1)
    args=arguments(view)
    if args is None:return None
    back,stake,key,public,_,jokers,hands=args
    try:
        values,_=build_features(back,stake,key,public,jokers,hands,pool,2,[b.get("status","Upcoming") for b in v["blinds"]],list(v.get("used") or []),[])
    except ValueError:return None
    c=np.asarray(values)
    # Both immediate and boss pressure must be represented, even if either is already easy.
    return .5*min(1.2,float(c[0]))+.5*min(1.2,float(c[3]))+.22*float(c[2]+c[5])


class Trader:
    def __init__(self,p):
        self.values=validate(p);self.start,self.threshold,self.cost=p["blue_trade"]["settings"]
        self.back=p["back"];self.stake=p["stake"];self.pending={};self.used={};self.stats=Counter()
        self.opening=Opening(p) if "blue_opening" in p else None

    def clear(self):
        self.pending.clear();self.used.clear()

    def choose(self,v,i,action,legal):
        stamp=(v["ante"],v["round"]);line=list(v.get("jokers") or []);stock=list(v.get("shop") or [])
        follow=self.pending.pop(i,None)
        if follow:
            when,slot,key,edition,remaining=follow
            if stamp==when and tuple((j.get("key"),j.get("edition")) for j in line)==remaining and slot<len(stock):
                item=stock[slot];code=f"buy {slot}"
                if (item.get("key"),item.get("edition"))==(key,edition) and code in legal:
                    self.stats["completed_swaps"]+=1;return code
        if (action not in ("end_shop","reroll") or v["ante"]<self.start or self.used.get(i)==stamp
            or not v.get("deck_catalog") or not v.get("blinds") or len(line)<2
            or any(j.get("hidden") for j in line) or v["blinds"][2]["key"]=="bl_amber_acorn"):return action
        cash=v["money"];stage=int(v["ante"]>2)+int(v["ante"]>5)
        def rating(card):
            return float(self.values[stage,CENTER[card["key"]]-2])
        possible=[]
        for slot,item in enumerate(stock):
            key=item.get("key")
            if key not in J:continue
            price=item["cost"];new=dict(key=key,edition=item.get("edition"),eternal=item.get("eternal",False),
                                        rental=item.get("rental",False),sell_cost=max(1,price//2))
            if f"buy {slot}" in legal:targets=[None]
            elif len(line)>=v["joker_limit"] and new["edition"]!="negative":
                targets=[h for h,old in enumerate(line) if f"sell_joker {h}" in legal and old.get("key") in J
                         and old["key"] not in NEVER and old.get("edition")!="negative" and not old.get("eternal")]
            else:targets=[]
            for h in targets:
                old=line[h] if h is not None else None
                net=price-(old.get("sell_cost",0) if old else 0)
                if cash-net<v.get("bank",0):continue
                prior=rating(new)-(rating(old) if old else 0)
                place=[j for k,j in enumerate(line) if k!=h]
                build=place+[new]
                possible.append((prior-.065*net,slot,h,net,prior,build,tuple((j.get("key"),j.get("edition")) for j in place)))
        if not possible:return action
        pool=[]
        for card in v["deck_catalog"]:
            if card.get("key") not in E:return action
            pool.extend([front(card)]*card["n"])
        if not pool or len(pool)!=v["total_n"]:return action
        pool.sort();base=capacity(v,line,pool,cash)
        if base is None:return action
        self.stats["shops_checked"]+=1;best=self.threshold;pick=None
        for _,slot,h,net,prior,build,remaining in sorted(possible,key=lambda x:-x[0])[:5]:
            new=capacity(v,build,pool,cash-net)
            if new is None:continue
            delta=new-base
            # Require an actual increase in projected scoring. Future growth and cost break close calls.
            if delta<.075:continue
            gain=delta+.10*np.clip(prior,-2,2)-self.cost*max(net,0)-.065*(h is not None)
            if gain>best:best=gain;pick=(slot,h,remaining)
        if pick is None:return action
        slot,h,remaining=pick;self.used[i]=stamp
        if h is None:self.stats["direct_buys"]+=1;return f"buy {slot}"
        self.stats["sales"]+=1;self.pending[i]=stamp,slot,stock[slot]["key"],stock[slot].get("edition"),remaining
        return f"sell_joker {h}"

    def apply(self,e,active,op,cm,ds):
        if self.opening:self.opening.apply(e,active,op,cm,ds)
        for i in np.flatnonzero(active&(e.glob_i[:,0]==2)&(np.rint(e.glob_f[:,0]*8)>=self.start)):
            ops=e.ops[i,:e.n_ops[i]];sel=ops[op[i],0]
            if sel not in (12,13) and i not in self.pending:continue
            stamp=round(float(e.glob_f[i,0])*8),round(float(e.glob_f[i,1])*24)
            if self.used.get(i)==stamp and i not in self.pending:continue
            g=e.game(int(i));v=market_view(g.encode(0,True,False,False),self.back,self.stake)
            if v is None:continue
            lookup={actioncode(r,0,0):j for j,r in enumerate(ops) if r[0] in (6,8,12,13)}
            action=actioncode(ops[op[i]],cm[i],ds[i]);new=self.choose(v,i,action,lookup)
            if new!=action:
                assert new in lookup
                op[i],cm[i],ds[i]=lookup[new],0,0

    def native(self,v,action,reason):
        if v["state"]!="SHOP":return action,reason
        answer=self.choose(v,0,action,set(v["legal"]))
        assert answer in v["legal"]
        return (answer,"visible_lineup_purchase") if answer!=action else (action,reason)


def evaluate(p,ss):
    a=Trader(p) if "blue_trade" in p else Opening(p) if "blue_opening" in p else None
    return run(p,ss,a)[0]


def train(back,stake):
    if stake>5 or max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-trade-1";d.mkdir(exist_ok=True);_,initial=check_gate(back,stake)
    file=anchor(st)
    if not file:
        write(d/"decision.json",dict(best=0,first={},confirm=None,qualified=False,reason="no compatible incumbent"));return
    base=read(file);plan=dict(source=sig(__file__),parent=sig(file),rules=[list(x) for x in RULES],fit=48,dev=[64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ss=seeds(f"BLUE-TRADE-FIT-{back}-{stake}",48);ranks=[]
    for j,r in enumerate(RULES,1):
        cfg=dict(settings=list(r),source=plan["source"],value=sig(FIT/"values.json"),capacity=sig(ROOT/".runtime/balatro_market_preview.pyd"))
        p=dict(base,blue_trade=cfg,initial_attempt=sha(encode(initial)));f=d/f"candidate{j:02}.json"
        if f.exists():assert read(f)==p
        else:write(f,p)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=run(p,ss,Trader(p));write(f,rows);write(d/f"stats-{j}.json",stats)
        ranks.append(sum(v["win"] for v in read(f)));print("Lineup calibration",back,stake,j,ranks[-1],flush=True)
    best=int(np.argmax(ranks))+1;p=read(d/f"candidate{best:02}.json");out={};b=None
    for label,n in zip(("A","B"),plan["dev"]):
        panel=seeds(f"BLUE-TRADE-VALIDATE-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json";f=d/f"held-{label}-{best}.json"
        if not ref.exists():write(ref,evaluate(base,panel))
        if not f.exists():
            rows,stats=run(p,panel,Trader(p));write(f,rows);write(d/f"stats-{label}.json",stats)
        out[label]=paired(read(f),read(ref));write(d/"development.json",out);print("Lineup validation",back,stake,label,out[label],flush=True)
        if label=="B":b=out[label]
        if label=="A" and out[label]["improved"]<=out[label]["lost"]:break
    ready=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,first={str(best):out["A"]},confirm=b,qualified=ready))
    if ready and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
