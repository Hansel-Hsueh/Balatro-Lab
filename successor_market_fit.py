"""Refit shop intervention rates for a higher stake using the native-winning policy as parent."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha
from market_assess import regular_games
from market_student import Advisor,LAB


def validate(p):
    data=p["adaptive_market"]
    assert data["source"]==sig(__file__) and data["adviser"]==sig(ROOT/"market_student.py")
    assert data["runtime"]==sig(ROOT/"market_assess.py")
    assert len(data["schedule"])==3 and set(data["schedule"])<={0,1,2,3}
    for spec in data["experts"]:
        weight=ROOT/spec["file"]
        assert spec["weight"]==sig(weight)==read(weight.parent/"validation.json")["policy"]


class StageAdvisor:
    def __init__(self,p):
        validate(p);data=p["adaptive_market"];self.schedule=np.array(data["schedule"],int)
        self.used={};self.experts=[]
        for row in data["experts"]:
            expert=Advisor(ROOT/row["file"],row["rule"]);expert.used=self.used;self.experts.append(expert)

    @property
    def stats(self):
        return {k:sum(getattr(a,k) for a in self.experts) for k in ("checked","changed")}

    def apply(self,e,active,op,cm,ds,back,stake):
        ante=np.rint(e.glob_f[:,0]*8)
        period=(ante>2).astype(int)+(ante>5).astype(int)
        for k,expert in enumerate(self.experts,1):
            mask=active & (e.glob_i[:,0]==2) & (self.schedule[period]==k)
            if mask.any():expert.apply(e,mask,op,cm,ds,back,stake)


def evaluate(p,ss):
    return regular_games(p,ss,after_guard=StageAdvisor(p))[0]


def train(back,stake):
    _,base=check_gate(back,stake)
    if certified(back,stake)[0]>=24 or max(inventory().get(back,{}),default=0)+1!=stake:return
    assert "market_student" in base and not any(k in base for k in ("budget","phase_choices","round_policy","gold_route"))
    stage=stage_path(back,stake);d=stage/"adaptive-shop-1";d.mkdir(exist_ok=True)
    old=base["market_student"];file=LAB/"student-32/policy.pt"
    new=dict(file=file.relative_to(ROOT).as_posix(),weight=sig(file));assert new["weight"]!=old["weight"]
    specs=[dict(file=old["file"],weight=old["weight"],rule=old["rule"]),dict(new,rule=[.79,.53,1]),dict(new,rule=[.64,.33,1])]
    route=dict(source=sig(__file__),runtime=sig(ROOT/"market_assess.py"),adviser=sig(ROOT/"market_student.py"),
               experts=specs,schedule=[1]*3)
    p={k:v for k,v in base.items() if k!="market_student"}
    p.update(initial_attempt=sha(encode(base)),adaptive_market=route)
    variants=[[2,2,2],[3,3,3],[2,1,1],[1,2,1],[1,1,2],[3,1,1],[1,3,1],[1,1,3],
              [0,2,1],[1,0,2],[1,2,0],[0,3,2],[2,3,1],[3,2,1]]
    plan=dict(parent=p["initial_attempt"],code=route["source"],experts=specs,variants=variants,train=[64,96])
    pf=d/"plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    active=list(range(len(variants)));score={}
    for group,n in enumerate(plan["train"]):
        ss=seeds(f"SUCCESSOR-MARKET-SELECT-{back}-{stake}-{group}",n)
        for j in active:
            candidate=dict(p,adaptive_market=dict(route,schedule=variants[j]))
            f=d/f"candidate{j+1:02}.json"
            if f.exists():assert read(f)==candidate
            else:write(f,candidate)
            ff=d/f"train-{group}-{j+1}.json"
            if not ff.exists():write(ff,evaluate(candidate,ss))
            score[j]=score.get(j,0)+sum(r["win"] for r in read(ff))
        active=sorted(active,key=lambda j:-score[j])[:3]
        print("Shop schedule training",back,stake,group+1,active,flush=True)
    j=active[0];p=read(d/f"candidate{j+1:02}.json");out={}
    for label,n in (("A",64),("B",80)):
        ss=seeds(f"GENERIC-HELD-{back}-{stake}-{label}",n)
        ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,regular_games(base,ss)[0])
        f=d/f"held-{label}-{j+1}.json"
        if not f.exists():write(f,evaluate(p,ss))
        out[label]=paired(read(f),read(ref));write(d/"development.json",out)
        if out[label]["improved"]<=out[label]["lost"]:break
    b=out.get("B");good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=j+1,first={str(j+1):out["A"]},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int);a=q.parse_args()
    train(a.back,a.stake)
