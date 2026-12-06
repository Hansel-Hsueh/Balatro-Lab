"""Train the next stake from the actual parent's policy and reusable combat and shop decisions."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from achievement_phase_policy import RoutedActor,evaluate,play
from achievement_shared import ordinary
from az_campaign import ROOT,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha


def learn(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    count,base=check_gate(back,stake);assert count<24 and "parent_native" in base
    assert not any(k in base for k in ("budget","tag_weights","market_student","round_policy","specialist_source"))
    st=stage_path(back,stake);d=st/"phase-successor-1";d.mkdir(exist_ok=True)
    old=base.get("phase_experts")
    if old:
        brains=[v["lowrank"] for v in old];start=base["phase_choices"]
    else:
        assert base.get("lowrank")
        shared=ROOT/"runs/achievement-training/shared-first"
        brains=[base["lowrank"],read(shared/"candidate16.json")["lowrank"],""];start=[0]*6
    candidates=[dict(lowrank=x,weight_digest=sha(x.encode())) for x in brains]
    keys=("back","stake","backbone","engine","source","w","parent_native","parent")
    p={k:base[k] for k in keys}
    p.update(initial_attempt=sha(encode(base)),phase_experts=candidates,phase_choices=start,
             phase_source=sig(ROOT/"achievement_phase_policy.py"),successor_source=sig(__file__))
    plan=dict(parent=p["initial_attempt"],code=p["successor_source"],expert_hashes=[x["weight_digest"] for x in candidates],
              rounds=9,openings=48,rule="paired coordinate search from the certified native parent's adapted strategy")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    actor=RoutedActor(p);ranked={tuple(start):0};anchor=tuple(start);rng=np.random.default_rng(62931+stake)
    for t in range(plan["rounds"]):
        ss=seeds(f"SUCCESSOR-PHASE-FIT-{back}-{stake}-{t}",plan["openings"])
        variants=[anchor]
        for bucket in (2*(t%3),2*(t%3)+1):
            for j in range(3):
                v=list(anchor);v[bucket]=j
                if tuple(v) not in variants:variants.append(tuple(v))
        while len(variants)<9:
            v=np.array(anchor);change=rng.choice(6,size=rng.integers(2,6),replace=False)
            v[change]=rng.integers(0,3,len(change));v=tuple(map(int,v))
            if v not in variants:variants.append(v)
        f=d/f"games{t+1:02}.json"
        if not f.exists():
            rows=play(actor,p,[s for s in ss for _ in variants],np.array(variants),
                      np.tile(np.arange(len(variants)),len(ss)),False);write(f,rows)
        rows=read(f);utility=np.array([sum(r["win"]+.018*min(8,r["proof"]["before_ante"]) for r in rows if r["option"]==j)
                                      for j in range(len(variants))])
        for j,v in enumerate(variants):ranked[v]=max(ranked.get(v,-100),float(utility[j]-utility[0]))
        anchor=variants[int(utility.argmax())];print("Inherited learning",back,stake,t+1,anchor,flush=True)
    valid=[v for v in sorted(ranked,key=lambda v:-ranked[v]) if v!=tuple(start)][:7]
    assert len(valid)>=2
    cohort=seeds(f"SUCCESSOR-PHASE-FINALISTS-{back}-{stake}",112)
    fs=d/"train-select.json"
    if not fs.exists():
        write(fs,play(actor,p,[s for s in cohort for _ in valid],np.array(valid),
                      np.tile(np.arange(len(valid)),len(cohort)),False))
    rows=read(fs);order=sorted(range(len(valid)),key=lambda i:-sum(r["win"] for r in rows if r["option"]==i))
    out={};conf=None
    for label,n in (("A",64),("B",80)):
        ss=seeds(f"GENERIC-HELD-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(base,ss) if old else ordinary(base,ss))
        reference=read(ref);out[label]={}
        for j in (order[:2] if label=="A" else [best]):
            pol=dict(p,phase_choices=list(valid[j]));write(d/f"candidate{j+1:02}.json",pol)
            fp=d/f"held-{label}-{j+1}.json"
            if not fp.exists():write(fp,play(actor,pol,ss,np.array([valid[j]]),np.zeros(n,int),True))
            out[label][j+1]=paired(read(fp),reference)
        write(d/"development.json",out)
        if label=="A":
            best=max(order[:2],key=lambda j:out["A"][j+1]["wins"])
            if out["A"][best+1]["improved"]<=out["A"][best+1]["lost"]:break
        else:conf=out["B"][best+1]
    good=bool(conf and conf["improved"]>conf["lost"])
    write(d/"decision.json",dict(first=out["A"],best=best+1,confirm=conf,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();learn(a.back,a.stake)
