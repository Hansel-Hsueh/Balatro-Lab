"""Measure the long-run value of using a spare discard before a winning hand."""
import argparse
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["purple"]:
    sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from az_campaign import read,seeds,sig,write
from copy_blue_select import paired
from copy_session import OUT
from achievement_decks import check_gate,episodes,stage_path
from gold_route import games as gold_games
from ladder_finetune import deploy
from ladder_store import sha,encode
from market_assess import regular_games
from public_spare_discard import SpareDiscard


def assess(p,ss):
    advice=SpareDiscard(p["spare_threshold"])
    if "gold_route" in p or p.get("back") not in (None,"b_plasma"):
        return regular_games(p,ss,after_guard=advice)
    from copy_rescue import Rescue
    from ladder_checked import run
    from ladder_e import Delta
    class Guarded(Rescue):
        def act(self,e,active):
            op,cm,ds,x=super().act(e,active)
            act=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],p["level"]))
            op,cm,ds=act[:,0].astype(np.int32),act[:,1].astype(np.uint32),act[:,2].astype(np.int32)
            advice.apply(e,active,op,cm,ds,"b_plasma",p["stake"])
            return op,cm,ds,x
    m,c=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    rows,_=run(m,c,ss,p["w"],0,p["level"],len(ss),False,0,p["look"],True,stake=p["stake"],
        actor_cls=Guarded,actor_kw=dict(p=p,net=head,cfg=c,stats={}),skip=True)
    return rows,dict(advice.stats)


def main():
    q=argparse.ArgumentParser();q.add_argument("domain");q.add_argument("--stake",type=int);a=q.parse_args()
    plasma=a.domain=="purple";gold=a.domain=="gold"
    if plasma:base=read(OUT/"stake-6-backbone-first/candidate12.json");d=OUT/"stake-6-spare-discard"
    elif gold:
        src=ROOT/"runs/gold-collection/checkered-route-1";rank=read(src/"decision.json")["results"]
        b=max(rank,key=lambda i:(rank[i]["wins"],rank[i]["potential_carries"]))
        base=read(src/f"candidate{int(b):02}.json");d=ROOT/"runs/gold-collection/checkered-spare-discard"
    else:
        count,base=check_gate(a.domain,a.stake);assert count<24
        d=stage_path(a.domain,a.stake)/"spare-discard-1"
    d.mkdir(exist_ok=True)
    sources={f:sig(ROOT/f) for f in ("public_spare_discard.py","spare_discard_assess.py","public_neural_round.py",
                                      "market_assess.py",".runtime/balatro_public_rounds.pyd")}
    p=dict(base,spare_threshold=.85,spare_source=sources,initial_attempt=sha(encode(base)))
    plan=dict(candidate=sha(encode(p)),parent=p["initial_attempt"],worlds=[4,12],
              criterion="all independent sampled discards retain the blind win and improve terminal resources")
    if (d/"plan.json").exists():assert plan==read(d/"plan.json")
    else:write(d/"plan.json",plan);write(d/"candidate01.json",p)
    out={}
    for label,n in (("A",80 if gold else 64),("B",96 if gold else 80)):
        if plasma:
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        elif gold:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "GOLD-SPARE-DISCARD-B",n)
            ref=src/f"dev-{b}.json" if label=="A" else d/"baseline-B.json"
            if not ref.exists():
                m,c=deploy(base);write(ref,gold_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        else:
            ss=seeds(f"GENERIC-HELD-{a.domain}-{a.stake}-{label}",n)
            ref=d.parent/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
            if not ref.exists():
                ref=d/f"baseline-{label}.json"
                if not ref.exists():
                    m,c=deploy(base);write(ref,episodes(m,c,base,ss)[0])
        fp=d/f"held-{label}.json"
        if not fp.exists():
            rr,stat=assess(p,ss);write(fp,rr);write(d/f"search-{label}.json",stat)
        rr=read(fp);prior=read(ref);out[label]=paired(rr,prior)
        if gold:out[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rr)
        write(d/"development.json",out);print("Spare discard test",a.domain,label,out[label],flush=True)
        if out[label]["wins"]<=out[label]["baseline"]:break
    conf=out.get("B")
    write(d/"decision.json",dict(first={"1":out["A"]},best=1,confirm=conf,qualified=bool(conf and conf["wins"]>conf["baseline"])))


if __name__=="__main__":main()
