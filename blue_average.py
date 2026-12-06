"""Average actual learned parameter updates for the late-round expert of a near-threshold relay."""
from pathlib import Path
import sys
import numpy as np
from achievement_decks import inventory,stage_path,check_gate
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_relay import evaluate,validate
from copy_blue_select import paired
from ladder_finetune import learnmodel,pack,unpack
from ladder_store import encode,sha

CONFIGS=[([.65,.35,0],[.65,.35,0]),([.25,.75,0],[.35,.65,0]),([.8,.2,0],[.25,.75,0]),
         ([.45,.35,.20],[.25,.45,.30]),([.45,.45,.10],[.8,.15,.05])]


def adapter(p,index=None):
    if "phase_experts" in p:
        role=p.get("successor_backbone",{}).get("expert",p["phase_choices"][4]) if index is None else index
        return p["phase_experts"][role]["lowrank"]
    return p.get("lowrank","")


def parameters(string):
    if not string:
        _,_,values=learnmodel({});string=pack(values)
    return {k:v.numpy() for k,v in unpack(string).items()}


def source_files(back,stake):
    stages=[stage_path(back,stake),stage_path(back,stake-1)]
    for st in stages:
        for folder in ("focused-1","econ-transfer-backbone","next-backbone-1"):
            d=st/folder
            if not (d/"decision.json").exists():continue
            checkpoints=sorted(d.glob("candidate[0-9][0-9].json"))
            if len(checkpoints)>=8:
                return [checkpoints[len(checkpoints)//2-1],checkpoints[3*len(checkpoints)//4-1],checkpoints[-1]]
    return [ROOT/f"runs/achievement-training/shared-first/candidate{k:02}.json" for k in (16,24,32)]


def train(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or stake>5 or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);parentf=st/"blue-relay-1/candidate.json";summary=st/"blue-relay-1/summary.json"
    if not summary.exists() or not 20<=read(summary)["wins"]<24:return
    parent=read(parentf);validate(parent);_,base=check_gate(back,stake)
    d=st/"blue-swa-1";d.mkdir(exist_ok=True);source=source_files(back,stake)
    role=parent["blue_relay"]["route"][7];slot=parent["blue_relay"]["experts"][role]
    anchor=read(ROOT/slot["file"]);idx=anchor.get("phase_choices",[0]*6)[4]
    donor=stage_path("b_erratic",4)/"econ-transfer-1/candidate.json"
    plan=dict(source=sig(__file__),compressor=sig(ROOT/"copy_average.py"),parent=sig(parentf),expert=role,subexpert=idx,
              locals={f.relative_to(ROOT).as_posix():sig(f) for f in source},other=sig(donor),configs=CONFIGS,fit=[48,64],validation=[64,80])
    from copy_average import mix
    if (d/"plan.json").exists():
        old=read(d/"plan.json")
        assert old["source"]==plan["source"] and old["parent"]==plan["parent"] and old["expert"]==role
        source=[ROOT/f for f in old["locals"]];assert all(sig(ROOT/f)==h for f,h in old["locals"].items())
    else:write(d/"plan.json",plan)
    parts=[parameters(adapter(read(f))) for f in source]
    smooth=parameters(mix(parts,[.2,.4,.4],[.2,.4,.4]))
    donors=[parameters(adapter(anchor,idx)),smooth,parameters(adapter(read(donor)))]
    allc=[]
    for j,(encoder,head) in enumerate(CONFIGS,1):
        cp=d/f"candidate{j:02}.json";expert=d/f"expert{j:02}.json"
        if not cp.exists():
            weights=mix(donors,encoder,head)
            if "phase_experts" in anchor:
                ex=list(anchor["phase_experts"]);ex[idx]=dict(ex[idx],lowrank=weights,weight_digest=sha(weights.encode()))
                q=dict(anchor,phase_experts=ex)
            else:q=dict(anchor,lowrank=weights)
            if expert.exists():assert read(expert)==q
            else:write(expert,q)
            xs=list(parent["blue_relay"]["experts"]);xs[role]=dict(file=expert.relative_to(ROOT).as_posix(),hash=sig(expert))
            candidate=dict(parent,initial_attempt=sha(encode(base)),blue_relay=dict(parent["blue_relay"],experts=xs),
                           blue_average=plan["source"])
            write(cp,candidate)
        allc.append(read(cp))
    scores={};remaining=list(range(len(allc)))
    for group,n in enumerate((48,64)):
        panel=seeds(f"BLUE-SWA-TRAIN-{back}-{stake}-{group}",n)
        for k in remaining:
            f=d/f"train-{group}-{k+1}.json"
            if not f.exists():write(f,evaluate(allc[k],panel))
            scores[k]=scores.get(k,0)+sum(r["win"] for r in read(f))
        remaining=sorted(remaining,key=lambda k:-scores[k])[:2]
        print("Blue averaged expert",back,stake,group,scores,flush=True)
    best=remaining[0]+1;candidate=allc[best-1];held={};b=None
    for label,n in (("A",64),("B",80)):
        panel=seeds(f"BLUE-SWA-HELD-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json";f=d/f"held-{label}-{best}.json"
        if not ref.exists():write(ref,evaluate(parent,panel))
        if not f.exists():write(f,evaluate(candidate,panel))
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print("Blue averaged expert validation",back,stake,label,held[label],flush=True)
        if label=="B":b=held[label]
        if label=="A" and held[label]["improved"]<=held[label]["lost"]:break
    good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
