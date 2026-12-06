"""Transfer shared ordinary-deck learning into the frozen Plasma or Checkered specialist."""
import argparse
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import read,seeds,sig,write
from copy_average import compress,quick
from copy_blue_select import paired
from copy_rescue import go
from copy_session import OUT
from gold_route import games
from ladder_finetune import LAYERS,deploy,learnmodel,pack,unpack
from ladder_store import encode,sha


def transfer(target,teacher,initial,encoder,head):
    out={}
    for tag in LAYERS:
        weight=encoder if tag in ("att","out","exp","con") else head
        b,a=compress([(target[tag+".B"],target[tag+".A"]),(teacher[tag+".B"],teacher[tag+".A"])],[1.,weight])
        out[tag+".B"],out[tag+".A"]=torch.from_numpy(b),torch.from_numpy(a)
    for k in target:
        if k in out:continue
        scale=encoder if k.startswith("out_norm.") else head
        out[k]=torch.from_numpy((target[k]+scale*(teacher[k]-initial[k])).astype(np.float32))
    return pack(out)


def play(p,ss,gold,full):
    if not gold and not full:return quick(p,ss)
    m,c=deploy(p)
    if gold:
        return games(m,c,p,ss,[p["gold_route"]],np.zeros(len(ss),int),set(p["missing_at_fit"]),not full)
    return go(m,c,p,ss,len(ss))


def main():
    q=argparse.ArgumentParser();q.add_argument("domain",choices=["purple","gold"]);a=q.parse_args()
    gold=a.domain=="gold";shared=ROOT/"runs/achievement-training/shared-first"
    if gold:
        src=ROOT/"runs/gold-collection/checkered-route-1";rank=read(src/"decision.json")["results"]
        baseline_round=max(rank,key=lambda i:(rank[i]["wins"],rank[i]["potential_carries"]))
        cp=src/f"candidate{int(baseline_round):02}.json";d=ROOT/"runs/gold-collection/checkered-cross-deck"
    else:
        cp=OUT/"stake-6-backbone-first/candidate12.json";d=OUT/"stake-6-cross-deck"
    d.mkdir(exist_ok=True);p0=read(cp)
    schedule=[(16,.15,.15),(16,.40,.20),(16,.55,.50),(16,.22,.65),
              (32,.15,.12),(32,.42,.25),(32,.65,.50),(32,.25,.75)]
    plan=dict(parent=sha(encode(p0)),source=sig(__file__),teachers=[sig(shared/f"candidate{t:02}.json") for t in (16,32)],
              schedule=[list(row) for row in schedule],train_panels=[72,112],checks=[80,96] if gold else [64,80],
              rule="Add changes learned across eleven decks to the specialist, select on new training seeds.")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    as_numpy=lambda v:{k:x.detach().numpy() for k,x in v.items()}
    target=as_numpy(unpack(p0["lowrank"]))
    _,_,params=learnmodel({})
    initial=as_numpy(params)
    teachers={t:as_numpy(unpack(read(shared/f"candidate{t:02}.json")["lowrank"])) for t in (16,32)}
    for i,(t,enc,head) in enumerate(schedule,1):
        f=d/f"candidate{i:02}.json"
        if not f.exists():
            p=dict(p0,lowrank=transfer(target,teachers[t],initial,enc,head),
                   cross_deck=dict(code=plan["source"],parent=plan["parent"],teacher=plan["teachers"][(16,32).index(t)],
                                   encoder=enc,head=head,round=t))
            write(f,p)
    scores={};candidates=list(range(1,len(schedule)+1))
    for phase,n in enumerate(plan["train_panels"]):
        ss=seeds(f"DEC03-{a.domain}-CROSS-DECK-{phase}",n)
        baseline=d/f"train-{phase}-parent.json"
        if not baseline.exists():write(baseline,play(p0,ss,gold,False))
        ref=read(baseline)
        for k in candidates:
            f=d/f"train-{phase}-{k:02}.json"
            if not f.exists():write(f,play(read(d/f"candidate{k:02}.json"),ss,gold,False))
            scores.setdefault(k,[]).append(paired(read(f),ref))
            write(d/"training-comparison.json",scores)
            print("Cross-deck fit",a.domain,phase,k,scores[k][-1]["wins"],"/",n,flush=True)
        candidates=sorted(candidates,key=lambda k:-sum(r["wins"] for r in scores[k]))[:3]
    best=candidates[0];p=read(d/f"candidate{best:02}.json");out={}
    for label,n in zip(("A","B"),plan["checks"]):
        if gold:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "CHECKERED-GOLD-CROSS-DECK-B",n)
            ref=src/f"dev-{baseline_round}.json" if label=="A" else d/"parent-B.json"
            if not ref.exists():write(ref,play(p0,ss,True,True))
        else:
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        f=d/f"held-{label}.json"
        if not f.exists():write(f,play(p,ss,gold,True))
        rows=read(f);baseline=read(ref);out[label]=paired(rows,baseline)
        tapes={r["seed"]:r["tape"] for r in baseline}
        out[label]["changed_games"]=sum(r["tape"]!=tapes[r["seed"]] for r in rows)
        if gold:out[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rows)
        write(d/"development.json",out)
        if out[label]["improved"]<=out[label]["lost"]:break
    confirmed="B" in out and out["B"]["improved"]>out["B"]["lost"]
    write(d/"decision.json",dict(best=best,confirmed=confirmed,development=out,candidate=sha(encode(p))))
    print("Cross-deck held tests",a.domain,out,flush=True)


if __name__=="__main__":main()
