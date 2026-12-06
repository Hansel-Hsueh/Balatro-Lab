"""Continue the Plasma policy with three independently sampled players on each fresh opening."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["--learn"]:
    sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha

OUT=ROOT/"runs/ladder-copy60"


def learn(d):
    import torch
    from achievement_shared import examples
    from copy_next_stake import ChildActor
    from ladder_checked import run
    from ladder_e import Delta
    from ladder_finetune import deploy,learnmodel,pack,update
    plan=read(d/"plan.json");parent=read(ROOT/plan["parent"]);g=plan["generation"]
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    p=read(d/f"candidate{last:02}.json") if last else parent
    model,cfg,params=learnmodel(p);opt=torch.optim.AdamW(params.values(),lr=.0002,weight_decay=.006)
    if last:opt.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
    elif plan.get("optimizer"):opt.load_state_dict(torch.load(ROOT/plan["optimizer"],weights_only=True))
    head=Delta();head.restore(p["delta"]);head.eval()
    if plan.get("optimizer"):assert sig(ROOT/plan["optimizer"])==plan["optimizer_hash"]
    for t in range(last,plan["rounds"]):
        ss=seeds(f"PURPLE-PLASMA-TRIPLETS-{g}",32,t*32)
        policy,c=deploy(p)
        rows,traces=run(policy,c,[s for s in ss for _ in range(3)],p["w"],6,p["level"],96,True,
                        92613+g*250+t,0,False,stake=6,actor_cls=ChildActor,actor_kw=dict(config=p,net=head),skip=True)
        del policy
        stats=update(model,params,opt,examples(rows,traces),41322+g*250+t,6500)
        p=dict(parent,lowrank=pack(params),plasma_triplet=dict(source=sig(__file__),generation=g,
                 round=t+1,parent_checkpoint=plan["parent_hash"]))
        assert p["lowrank"]!=parent["lowrank"]
        write(d/f"games{t+1:02}.json",rows);write(d/f"metrics{t+1:02}.json",stats)
        torch.save(opt.state_dict(),d/f"opt{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("Plasma triplets",g,t+1,sum(r["win"] for r in rows),len(rows),flush=True)


def evaluate(p,ss,fast=False):
    from plasma_growth_study import evaluate as run
    return run(p,ss,quick=fast)[0]


def train(g):
    d=OUT/f"stake-6-purple-triplet-{g:03}";d.mkdir(exist_ok=True)
    if not (d/"plan.json").is_file():
        ref=OUT/"stake-6-backbone-first/candidate12.json";opt=None
        if g>1:
            old=d.with_name(f"stake-6-purple-triplet-{g-1:03}")
            decision=read(old/"decision.json");previous=read(old/"plan.json");k=int(decision["best"])
            a=decision["first"][str(k)];b=decision["confirm"]
            if a["wins"]>=a["baseline"] and (not b or b["wins"]>=b["baseline"]):
                ref=old/f"candidate{k:02}.json";opt=old/f"opt{k:02}.pt"
            else:
                ref=ROOT/previous["parent"]
                if previous.get("optimizer"):opt=ROOT/previous["optimizer"]
        plan=dict(source=sig(__file__),generation=g,parent=ref.relative_to(ROOT).as_posix(),parent_hash=sig(ref),
                  rounds=16,checks=[8,16],training=[32,3],selection=64,panels=[64,80],
                  optimizer=opt.relative_to(ROOT).as_posix() if opt else None,optimizer_hash=sig(opt) if opt else None)
        write(d/"plan.json",plan)
    plan=read(d/"plan.json");ref=ROOT/plan["parent"]
    assert plan["source"]==sig(__file__) and sig(ref)==plan["parent_hash"]
    if not (d/f"candidate{plan['rounds']:02}.json").is_file():
        subprocess.run([sys.executable,"-B","-u",__file__,"--learn",str(d)],cwd=ROOT,check=True)
    selection=seeds(f"PURPLE-PLASMA-TRIPLET-SELECT-{g}",64)
    used=set(selection);count={}
    for j in range(1,g+1):
        folder=d.with_name(f"stake-6-purple-triplet-{j:03}")
        for f in folder.glob("games[0-9]*.json"):
            used.update(r["seed"] for r in read(f))
        if j<g:used.update(read(folder/"prior-seeds.json"))
    for k in plan["checks"]:
        f=d/f"train-select-{k}.json"
        if not f.exists():write(f,evaluate(read(d/f"candidate{k:02}.json"),selection,True))
        count[k]=sum(r["win"]+.005*r["proof"]["before_ante"] for r in read(f))
    best=max(count,key=count.get);winner=read(d/f"candidate{best:02}.json");results={}
    for label,n in zip(("A","B"),plan["panels"]):
        cohort=seeds(f"PURPLE-PLASMA-TRIPLET-HELD-{g}-{label}",n)
        assert not set(cohort)&used;used.update(cohort)
        for f,p in ((d/f"baseline-{label}.json",read(ref)),(d/f"held-{label}-{best}.json",winner)):
            if not f.is_file():write(f,evaluate(p,cohort))
        results[label]=paired(read(d/f"held-{label}-{best}.json"),read(d/f"baseline-{label}.json"))
        write(d/"development.json",results)
        if results[label]["improved"]<=results[label]["lost"]:break
    good=len(results)==2 and all(r["improved"]>r["lost"] for r in results.values())
    write(d/"prior-seeds.json",sorted(used))
    write(d/"decision.json",dict(best=best,first={str(best):results["A"]},confirm=results.get("B"),qualified=good))


if __name__=="__main__":
    if sys.argv[1]=="--learn":learn(Path(sys.argv[2]))
    else:train(int(sys.argv[3]))
