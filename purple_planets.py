"""Calibrate spending on hand levels using public hand frequency, growth and remaining shops."""
from collections import Counter
import sys
import numpy as np
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_opening import anchor,run
from blue_benchmark import runner
from copy_blue_select import paired
from ladder_store import encode,sha
from native_visible import CENTER,H

PLANETS = [CENTER["c_"+k] for k in "eris ceres planet_x neptune mars earth jupiter saturn venus uranus mercury pluto".split()]
PACKS = {CENTER[k] for k in CENTER if k.startswith("p_celestial")}
RULES = [[2,17,24,1],[3,13,19,2],[2,22,34,1],[4,8,14,3]]


def validate(p):
    conf=p["purple_planets"]
    assert conf["source"]==sig(__file__) and len(conf["rule"])==4
    assert p["back"]!="b_plasma" and 1<=p["stake"]<=8


class PlanetPlan:
    def __init__(self,p):
        validate(p)
        self.start,self.reserve,self.roll_cash,self.max_roll=p["purple_planets"]["rule"]
        self.counts={}
        self.stats=Counter()

    def choose(self,i,ids,tf,f,ops,old):
        kind=ops[:,0];chosen=int(kind[old]);ante=round(float(f[0])*8)
        if ante<self.start or chosen not in (5,8,9,11,12,13,15,16):
            return old
        hand=np.flatnonzero(ids[:,0]==10)
        if not len(hand):
            return old
        h=ids[hand,7].astype(int)
        valid=(h>=0)&(h<12)&(tf[hand,5]>.5)
        hand,h=hand[valid],h[valid]
        if not len(h):
            return old
        counts=np.expm1(np.maximum(tf[hand,3],0))
        if counts.max()<2:
            return old
        levels=np.maximum(1.,tf[hand,0]*10)
        # Estimate which investment will actually score across the remaining rounds.
        # A high-count obsolete hand loses weight to an already developed alternative.
        usage=counts/((counts.sum()+1.)**.5)
        power=usage*(1.+.20*np.minimum(levels-1.,8.))
        target=CENTER["c_black_hole"]
        if max(power)<=0:
            return old
        wanted=PLANETS[h[int(np.argmax(power))]]
        at=ops[:,1].clip(0,len(ids)-1)
        key=ids[at,1]
        cash=float(f[7])*25
        reserve=max(0,self.reserve-5*max(0,ante-5))
        if chosen in (5,8,9,15) and key[old] in (target,wanted):
            return old
        for k in (5,15,9,8):
            if k==15 and chosen not in (15,16):
                continue
            if k in (8,9) and chosen not in (12,13):
                continue
            eligible=np.flatnonzero((kind==k)&(ops[:,2]==0)&(ops[:,3]==0)&np.isin(key,[wanted,target]))
            for j in eligible:
                if k in (8,9) and cash-float(tf[at[j],2])*10<reserve:
                    continue
                self.stats["target_planets"]+=1
                return int(j)
        if chosen not in (12,13):
            return old
        packs=np.flatnonzero((kind==11)&np.isin(key,list(PACKS)))
        for j in packs:
            if cash-float(tf[at[j],2])*10>=reserve:
                self.stats["celestial_packs"]+=1
                return int(j)
        stamp=(ante,round(float(f[1])*24))
        when,n=self.counts.get(i,(None,0))
        if when!=stamp:n=0
        reroll=np.flatnonzero(kind==12)
        cost=float(f[14])*5
        threshold=max(reserve+5,self.roll_cash-5*max(0,ante-5))
        if chosen==13 and n<self.max_roll and len(reroll) and cash-cost>=threshold and ante>=3:
            self.counts[i]=(stamp,n+1)
            self.stats["extra_rerolls"]+=1
            return int(reroll[0])
        return old

    def apply(self,e,active,op,cm,ds):
        for i in np.flatnonzero(active&np.isin(e.glob_i[:,0],[2,3])):
            nt,no=e.n_tokens[i],e.n_ops[i]
            j=self.choose(i,e.tok_i[i,:nt],e.tok_f[i,:nt],e.glob_f[i],e.ops[i,:no],op[i])
            if j!=op[i]:
                op[i],cm[i],ds[i]=j,0,0

    def native(self,v,action,why):
        if v["state"] not in ("SHOP","TAROT_PACK","PLANET_PACK","STANDARD_PACK","BUFFOON_PACK","SPECTRAL_PACK"):
            return action,why
        from achievement_native import encode_view
        legal=[a for a in v["legal"] if not a.startswith(("move_joker ","move_hand "))]
        d,maps=encode_view(v,legal)
        matches=[j for j,m in enumerate(maps) if action in m.values()]
        if len(matches)!=1:
            return action,why
        old=matches[0];nt,no=int(d["n_tokens"]),int(d["n_ops"])
        j=self.choose(0,d["tok_i"][:nt],d["tok_f"][:nt],d["glob_f"],d["ops"][:no],old)
        if old==j:return action,why
        new=maps[j].get(0)
        assert new in legal
        return new,"trained_planet_budget"


def evaluate(p,ss):
    adviser=PlanetPlan(p)
    return run(p,ss,adviser)[0]


def train(back,stake):
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:
        return
    st=stage_path(back,stake)
    d=st/"purple-planets-1";d.mkdir(exist_ok=True)
    _,base=check_gate(back,stake)
    if not (d/"plan.json").exists():
        ref=anchor(st)
        if ref is None:
            write(d/"decision.json",dict(best=0,qualified=False,reason="no compatible parent"))
            return
        q=read(ref)
        if any(k in q for k in ("blue_trade","blue_draw","blue_opening","purple_planets")):
            write(d/"decision.json",dict(best=0,qualified=False,reason="incompatible active adviser"))
            return
        write(d/"plan.json",dict(source=sig(__file__),parent=ref.relative_to(ROOT).as_posix(),parent_hash=sig(ref),
                                rules=RULES,panels=[48,64,80]))
    plan=read(d/"plan.json");ref=ROOT/plan["parent"]
    assert sig(ref)==plan["parent_hash"] and sig(__file__)==plan["source"]
    q=read(ref);tag=f"PURPLE-HAND-GROWTH-{back}-{stake}";scores=[]
    for k,rule in enumerate(plan["rules"],1):
        p=dict(q,initial_attempt=sha(encode(base)),purple_planets=dict(source=sig(__file__),rule=rule))
        write(d/f"candidate{k:02}.json",p)
        f=d/f"train-{k}.json"
        if not f.exists():
            policy=PlanetPlan(p)
            rows,stats=run(p,seeds(tag+"-FIT",48),policy)
            write(d/f"stats-{k}.json",stats)
            write(f,rows)
        scores.append(sum(r["win"]+.005*r["proof"]["before_ante"] for r in read(f)))
    best=int(np.argmax(scores))+1
    p=read(d/f"candidate{best:02}.json")
    results={}
    for label,n in zip(("A","B"),plan["panels"][1:]):
        ss=seeds(tag+"-"+label,n);b=d/f"baseline-{label}.json";f=d/f"held-{label}-{best}.json"
        if not b.exists():write(b,runner(q,ss))
        if not f.exists():write(f,evaluate(p,ss))
        results[label]=paired(read(f),read(b));write(d/"development.json",results)
        print(back,label,results[label],flush=True)
        if results[label]["improved"]<=results[label]["lost"]:break
    good=len(results)==2 and all(r["improved"]>r["lost"] for r in results.values())
    write(d/"decision.json",dict(best=best,first={str(best):results["A"]},confirm=results.get("B"),qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":
    train(sys.argv[1],int(sys.argv[2]))
