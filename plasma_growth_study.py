"""Calibrate future joker value and verify it against the original Plasma Purple player."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import read,seeds,sig,write
from copy_blue_select import paired
from copy_portfolio import PortfolioActor
from copy_rescue import Rescue
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from plasma_growth import FIT,Growth,fit

OUT=ROOT/"runs/ladder-copy60"


def evaluate(p,ss,quick=False):
    a=Growth(p) if "plasma_growth" in p else None
    class Projected(PortfolioActor if quick else Rescue):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            if a:a.apply(e,active,op,cm,ds)
            return op,cm,ds,extra
    m,c=deploy(p);head=Delta();head.restore(p["delta"]);head.eval();kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=c
    rows,_=run(m,c,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],
               True,stake=6,actor_cls=Projected,actor_kw=kw,skip=True)
    return rows,dict(a.stats) if a else {}


def train():
    fit()
    d=OUT/"stake-6-purple-growth-001";d.mkdir(exist_ok=True)
    fp=OUT/"stake-6-backbone-first/candidate12.json";base=read(fp)
    plan=dict(source=sig(__file__),fit=sig(FIT),reference=sig(fp),rules=[[2,.45,.06],[3,.7,.06],[2,.8,.13]],
              panels=[48,64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    held={};scores=[]
    for k,rule in enumerate(plan["rules"],1):
        p=dict(base,back="b_plasma",plasma_growth=dict(source=sig(ROOT/"plasma_growth.py"),fit=sig(FIT),
               capacity=sig(ROOT/".runtime/balatro_market_preview.pyd"),rule=rule))
        write(d/f"candidate{k:02}.json",p)
        f=d/f"train-{k}.json"
        if not f.exists():
            rows,stats=evaluate(p,seeds("PURPLE-SCALING-JOKERS-FIT",48),True)
            write(d/f"stats-{k}.json",stats);write(f,rows)
        scores.append(sum(r["win"]+.006*r["proof"]["before_ante"] for r in read(f)))
    best=int(np.argmax(scores))+1;p=read(d/f"candidate{best:02}.json")
    used=set(read(FIT)["training_seeds"])|set(seeds("PURPLE-SCALING-JOKERS-FIT",48))
    for label,n in zip(("A","B"),plan["panels"][1:]):
        ss=seeds("PURPLE-SCALING-JOKERS-"+label,n);assert not set(ss)&used;used.update(ss)
        for f,model in ((d/f"baseline-{label}.json",base),(d/f"held-{label}-{best}.json",p)):
            if not f.exists():
                rows,stats=evaluate(model,ss);write(f,rows)
                if model is p:write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(d/f"held-{label}-{best}.json"),read(d/f"baseline-{label}.json"))
        write(d/"development.json",held)
        if held[label]["improved"]<=held[label]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=best,qualified=good,first={str(best):held["A"]},confirm=held.get("B")))


if __name__=="__main__":train()
